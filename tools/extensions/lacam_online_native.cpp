#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <numpy/arrayobject.h>

#include <cstdint>
#include <exception>
#include <mutex>
#include <string>
#include <unordered_map>

#include <lacam.hpp>
#include <post_processing.hpp>

namespace {

// Graph 缓存：同一个 map 文件只读一次磁盘、建一次图
// Graph cache: each map file is read from disk and built only once
std::unordered_map<std::string, Graph*> g_graph_cache;
std::mutex g_graph_cache_mutex;

Graph* get_or_create_graph(const std::string& map_file) {
    std::lock_guard<std::mutex> lock(g_graph_cache_mutex);
    auto it = g_graph_cache.find(map_file);
    if (it != g_graph_cache.end()) return it->second;
    auto* g = new Graph(map_file);
    g_graph_cache[map_file] = g;
    return g;
}

uint8_t encode_action(int64_t cur_row, int64_t cur_col, int64_t next_row, int64_t next_col) {
    const int64_t dr = next_row - cur_row;
    const int64_t dc = next_col - cur_col;

    if (dr == 0 && dc == 1) {
        return 1;
    }
    if (dr == 0 && dc == -1) {
        return 2;
    }
    if (dr == -1 && dc == 0) {
        return 3;
    }
    if (dr == 1 && dc == 0) {
        return 4;
    }
    return 0;
}

// Shared helper: build the output dict {positions, actions, goals, steps, agent_num}
// from a solved Instance + Solution.  Must be declared before the Python bindings use it.
static PyObject* _build_result_dict(const Instance& ins, const Solution& solution) {
    const npy_intp steps    = static_cast<npy_intp>(solution.size());
    const npy_intp n_agents = static_cast<npy_intp>(ins.N);

    npy_intp pos_dims[3]   = {steps, n_agents, 2};
    npy_intp act_dims[2]   = {steps, n_agents};
    npy_intp goals_dims[2] = {n_agents, 2};

    PyObject* positions_obj  = PyArray_SimpleNew(3, pos_dims,   NPY_INT64);
    PyObject* actions_obj    = PyArray_SimpleNew(2, act_dims,   NPY_UINT8);
    PyObject* goals_obj      = PyArray_SimpleNew(2, goals_dims, NPY_INT64);

    if (!positions_obj || !actions_obj || !goals_obj) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to allocate numpy arrays");
        Py_XDECREF(positions_obj); Py_XDECREF(actions_obj); Py_XDECREF(goals_obj);
        return nullptr;
    }

    auto* positions = reinterpret_cast<int64_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(positions_obj)));
    auto* actions   = reinterpret_cast<uint8_t*> (PyArray_DATA(reinterpret_cast<PyArrayObject*>(actions_obj)));
    auto* goals_out = reinterpret_cast<int64_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(goals_obj)));

    for (npy_intp i = 0; i < n_agents; ++i) {
        const auto* gv = ins.goals[static_cast<size_t>(i)];
        goals_out[i * 2 + 0] = static_cast<int64_t>(gv->y);
        goals_out[i * 2 + 1] = static_cast<int64_t>(gv->x);
    }

    for (npy_intp t = 0; t < steps; ++t) {
        const auto& config      = solution[static_cast<size_t>(t)];
        const auto& next_config = solution[static_cast<size_t>((t + 1 < steps) ? (t + 1) : t)];
        for (npy_intp i = 0; i < n_agents; ++i) {
            const auto* cur_v  = config[static_cast<size_t>(i)];
            const auto* next_v = next_config[static_cast<size_t>(i)];
            const int64_t cr = static_cast<int64_t>(cur_v->y),  cc = static_cast<int64_t>(cur_v->x);
            const int64_t nr = static_cast<int64_t>(next_v->y), nc = static_cast<int64_t>(next_v->x);
            const npy_intp pb = (t * n_agents + i) * 2;
            positions[pb + 0] = cr;
            positions[pb + 1] = cc;
            actions[t * n_agents + i] = encode_action(cr, cc, nr, nc);
        }
    }

    PyObject* result     = PyDict_New();
    PyObject* steps_o    = PyLong_FromLongLong(static_cast<long long>(steps));
    PyObject* agentnum_o = PyLong_FromLongLong(static_cast<long long>(n_agents));

    if (!result || !steps_o || !agentnum_o ||
        PyDict_SetItemString(result, "positions",  positions_obj) != 0 ||
        PyDict_SetItemString(result, "actions",    actions_obj)   != 0 ||
        PyDict_SetItemString(result, "goals",      goals_obj)     != 0 ||
        PyDict_SetItemString(result, "steps",      steps_o)       != 0 ||
        PyDict_SetItemString(result, "agent_num",  agentnum_o)    != 0) {
        Py_XDECREF(result); Py_XDECREF(positions_obj); Py_XDECREF(actions_obj);
        Py_XDECREF(goals_obj); Py_XDECREF(steps_o); Py_XDECREF(agentnum_o);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "Failed to build result dict");
        return nullptr;
    }

    Py_XDECREF(positions_obj); Py_XDECREF(actions_obj); Py_XDECREF(goals_obj);
    Py_XDECREF(steps_o); Py_XDECREF(agentnum_o);
    return result;
}

}  // namespace

static PyObject* generate_lacam_solution_cpp(PyObject* self, PyObject* args, PyObject* kwargs) {
    (void)self;
    const char* map_file_cstr = nullptr;
    int agent_num = 0;
    int seed = 0;
    int time_limit_sec = 2;
    int verbose = 0;

    static const char* kwlist[] = {
        "map_file",
        "agent_num",
        "seed",
        "time_limit_sec",
        "verbose",
        nullptr,
    };

    if (!PyArg_ParseTupleAndKeywords(
            args,
            kwargs,
            "sii|ii",
            const_cast<char**>(kwlist),
            &map_file_cstr,
            &agent_num,
            &seed,
            &time_limit_sec,
            &verbose)) {
        return nullptr;
    }

    if (agent_num <= 0) {
        PyErr_SetString(PyExc_ValueError, "agent_num must be > 0");
        return nullptr;
    }
    if (time_limit_sec <= 0) {
        PyErr_SetString(PyExc_ValueError, "time_limit_sec must be > 0");
        return nullptr;
    }

    try {
        const std::string map_file(map_file_cstr);

        // 使用缓存的 Graph，避免每次从磁盘读文件
        // Use cached Graph to avoid reading from disk every call
        Graph* cached_graph = get_or_create_graph(map_file);

        // 用缓存的 Graph 随机生成 starts/goals（复刻 Instance(map_file, N, seed) 的逻辑）
        // Randomly generate starts/goals using cached Graph (mirrors Instance(map_file, N, seed))
        const int K = cached_graph->size();
        auto MT = std::mt19937(seed);

        Config cfg_starts, cfg_goals;
        {
            auto s_indexes = std::vector<int>(K);
            std::iota(s_indexes.begin(), s_indexes.end(), 0);
            std::shuffle(s_indexes.begin(), s_indexes.end(), MT);
            for (int i = 0; i < K && static_cast<int>(cfg_starts.size()) < agent_num; ++i) {
                cfg_starts.push_back(cached_graph->V[s_indexes[i]]);
            }
        }
        {
            auto g_indexes = std::vector<int>(K);
            std::iota(g_indexes.begin(), g_indexes.end(), 0);
            std::shuffle(g_indexes.begin(), g_indexes.end(), MT);
            for (int i = 0; i < K && static_cast<int>(cfg_goals.size()) < agent_num; ++i) {
                cfg_goals.push_back(cached_graph->V[g_indexes[i]]);
            }
        }

        const Instance ins(cached_graph, cfg_starts, cfg_goals, static_cast<uint>(agent_num));
        if (!ins.is_valid(0)) {
            PyErr_SetString(PyExc_RuntimeError, "Invalid MAPF instance for the given map/agent_num");
            return nullptr;
        }

        // 关闭 FLG_STAR，找到第一个可行解就停止，不继续优化
        // Disable FLG_STAR: stop at first feasible solution, skip refinement
        // 对比测试：128 agents makespan 57.6 vs 53.5 (+7.5%)，速度快 34x
        //          64 agents makespan 50.3 vs 48.7 (+3.3%)，速度快 87x
        //          32 agents 及以下差异 <1%
        Planner::FLG_STAR = false;

        const Deadline deadline(static_cast<double>(time_limit_sec) * 1000.0);
        Solution solution;
        bool feasible = false;
        PyThreadState* thread_state = nullptr;
        try {
            thread_state = PyEval_SaveThread();
            solution = solve(ins, verbose - 1, &deadline, seed);
            feasible = !solution.empty() && is_feasible_solution(ins, solution, 0);
            PyEval_RestoreThread(thread_state);
            thread_state = nullptr;
        } catch (...) {
            if (thread_state != nullptr) {
                PyEval_RestoreThread(thread_state);
                thread_state = nullptr;
            }
            throw;
        }

        if (solution.empty()) {
            PyErr_SetString(PyExc_RuntimeError, "LACAM failed to find a solution");
            return nullptr;
        }
        if (!feasible) {
            PyErr_SetString(PyExc_RuntimeError, "LACAM returned an infeasible solution");
            return nullptr;
        }

        return _build_result_dict(ins, solution);
    } catch (const std::exception& e) {
        PyErr_Format(PyExc_RuntimeError, "LACAM generation failed: %s", e.what());
        return nullptr;
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "LACAM generation failed with unknown exception");
        return nullptr;
    }
}

// New function: accepts explicit start/goal positions from .scen files instead of a random seed.
// starts / goals: numpy int64 arrays of shape (N, 2) — each row is [row, col] (y, x).
static PyObject* generate_lacam_solution_from_positions_cpp(PyObject* self, PyObject* args, PyObject* kwargs) {
    (void)self;
    const char* map_file_cstr = nullptr;
    PyObject* starts_obj = nullptr;
    PyObject* goals_obj  = nullptr;
    int time_limit_sec = 2;
    int verbose = 0;

    static const char* kwlist[] = {"map_file", "starts", "goals", "time_limit_sec", "verbose", nullptr};

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "sOO|ii",
            const_cast<char**>(kwlist),
            &map_file_cstr, &starts_obj, &goals_obj, &time_limit_sec, &verbose)) {
        return nullptr;
    }
    if (time_limit_sec <= 0) {
        PyErr_SetString(PyExc_ValueError, "time_limit_sec must be > 0");
        return nullptr;
    }

    PyArrayObject* starts_arr = reinterpret_cast<PyArrayObject*>(
        PyArray_FROM_OTF(starts_obj, NPY_INT64, NPY_ARRAY_IN_ARRAY));
    PyArrayObject* goals_arr  = reinterpret_cast<PyArrayObject*>(
        PyArray_FROM_OTF(goals_obj,  NPY_INT64, NPY_ARRAY_IN_ARRAY));

    if (!starts_arr || !goals_arr) {
        Py_XDECREF(starts_arr); Py_XDECREF(goals_arr);
        return nullptr;
    }
    if (PyArray_NDIM(starts_arr) != 2 || PyArray_DIM(starts_arr, 1) != 2 ||
        PyArray_NDIM(goals_arr)  != 2 || PyArray_DIM(goals_arr,  1) != 2 ||
        PyArray_DIM(starts_arr, 0) != PyArray_DIM(goals_arr, 0)) {
        Py_DECREF(starts_arr); Py_DECREF(goals_arr);
        PyErr_SetString(PyExc_ValueError, "starts and goals must both be shape (N, 2) with the same N");
        return nullptr;
    }

    const int agent_num       = static_cast<int>(PyArray_DIM(starts_arr, 0));
    const int64_t* starts_ptr = reinterpret_cast<const int64_t*>(PyArray_DATA(starts_arr));
    const int64_t* goals_ptr  = reinterpret_cast<const int64_t*>(PyArray_DATA(goals_arr));

    if (agent_num <= 0) {
        Py_DECREF(starts_arr); Py_DECREF(goals_arr);
        PyErr_SetString(PyExc_ValueError, "agent_num must be > 0");
        return nullptr;
    }

    try {
        const std::string map_file(map_file_cstr);
        Graph* cached_graph = get_or_create_graph(map_file);

        Config cfg_starts, cfg_goals;
        cfg_starts.reserve(agent_num);
        cfg_goals.reserve(agent_num);

        for (int i = 0; i < agent_num; ++i) {
            const int sr    = static_cast<int>(starts_ptr[i * 2 + 0]);  // row = y
            const int sc    = static_cast<int>(starts_ptr[i * 2 + 1]);  // col = x
            const int u_idx = sr * cached_graph->width + sc;
            if (u_idx < 0 || u_idx >= static_cast<int>(cached_graph->U.size()) || cached_graph->U[u_idx] == nullptr) {
                Py_DECREF(starts_arr); Py_DECREF(goals_arr);
                PyErr_Format(PyExc_ValueError, "Start (%d,%d) for agent %d is a wall or out of bounds", sr, sc, i);
                return nullptr;
            }
            cfg_starts.push_back(cached_graph->U[u_idx]);
        }

        for (int i = 0; i < agent_num; ++i) {
            const int gr    = static_cast<int>(goals_ptr[i * 2 + 0]);
            const int gc    = static_cast<int>(goals_ptr[i * 2 + 1]);
            const int u_idx = gr * cached_graph->width + gc;
            if (u_idx < 0 || u_idx >= static_cast<int>(cached_graph->U.size()) || cached_graph->U[u_idx] == nullptr) {
                Py_DECREF(starts_arr); Py_DECREF(goals_arr);
                PyErr_Format(PyExc_ValueError, "Goal (%d,%d) for agent %d is a wall or out of bounds", gr, gc, i);
                return nullptr;
            }
            cfg_goals.push_back(cached_graph->U[u_idx]);
        }

        Py_DECREF(starts_arr); starts_arr = nullptr;
        Py_DECREF(goals_arr);  goals_arr  = nullptr;

        const Instance ins(cached_graph, cfg_starts, cfg_goals, static_cast<uint>(agent_num));
        if (!ins.is_valid(0)) {
            PyErr_SetString(PyExc_RuntimeError, "Invalid MAPF instance (duplicate starts/goals or unreachable goal)");
            return nullptr;
        }

        Planner::FLG_STAR = false;

        const Deadline deadline(static_cast<double>(time_limit_sec) * 1000.0);
        Solution solution;
        bool feasible = false;
        PyThreadState* thread_state = nullptr;
        try {
            thread_state = PyEval_SaveThread();
            solution = solve(ins, verbose - 1, &deadline, 0);
            feasible = !solution.empty() && is_feasible_solution(ins, solution, 0);
            PyEval_RestoreThread(thread_state);
            thread_state = nullptr;
        } catch (...) {
            if (thread_state != nullptr) { PyEval_RestoreThread(thread_state); thread_state = nullptr; }
            throw;
        }

        if (solution.empty()) { PyErr_SetString(PyExc_RuntimeError, "LACAM failed to find a solution"); return nullptr; }
        if (!feasible)        { PyErr_SetString(PyExc_RuntimeError, "LACAM returned an infeasible solution"); return nullptr; }

        return _build_result_dict(ins, solution);

    } catch (const std::exception& e) {
        Py_XDECREF(starts_arr); Py_XDECREF(goals_arr);
        PyErr_Format(PyExc_RuntimeError, "LACAM generation failed: %s", e.what());
        return nullptr;
    } catch (...) {
        Py_XDECREF(starts_arr); Py_XDECREF(goals_arr);
        PyErr_SetString(PyExc_RuntimeError, "LACAM generation failed with unknown exception");
        return nullptr;
    }
}

static PyMethodDef module_methods[] = {
    {"generate_lacam_solution_cpp",
     reinterpret_cast<PyCFunction>(generate_lacam_solution_cpp),
     METH_VARARGS | METH_KEYWORDS,
     "Generate one MAPF scenario using LACAM with a random seed."},
    {"generate_lacam_solution_from_positions_cpp",
     reinterpret_cast<PyCFunction>(generate_lacam_solution_from_positions_cpp),
     METH_VARARGS | METH_KEYWORDS,
     "Generate one MAPF scenario using LACAM with explicit start/goal positions from a .scen file."},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef module_definition = {
    PyModuleDef_HEAD_INIT,
    "lacam_online_native",
    "Native C++ online MAPF scenario generation via LACAM",
    -1,
    module_methods
};

PyMODINIT_FUNC PyInit_lacam_online_native(void) {
    import_array();
    return PyModule_Create(&module_definition);
}
