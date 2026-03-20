// pybind_module.cpp
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "engine.h"
#include <iostream>

namespace py = pybind11;

// Helper: convert 0-63 square index to (row, col)
inline std::pair<int,int> sq_to_rowcol(int sq) {
    return { sq / 8, sq % 8 };
}

inline py::object promo_to_python(int promotion) {
    switch (promotion) {
        case PYRRHIC_FLAG_QPROMO: return py::str("q");
        case PYRRHIC_FLAG_RPROMO: return py::str("r");
        case PYRRHIC_FLAG_BPROMO: return py::str("b");
        case PYRRHIC_FLAG_NPROMO: return py::str("n");
        default: return py::none();
    }
}

PYBIND11_MODULE(cpp_engine, m) {
    m.doc() = "C++ chess engine module using pybind11";

    // Expose Move struct
    py::class_<Move>(m, "Move")
        .def_readwrite("from_sq", &Move::from_sq)
        .def_readwrite("to_sq", &Move::to_sq)
        .def_readwrite("promotion", &Move::promotion);

    // Expose Board class
    py::class_<Board> board(m, "Board");
    board
        .def(py::init<>())

        .def("from_python", &Board::from_python,
             py::arg("bitboards"), py::arg("side"),
             py::arg("castling"), py::arg("ep_file"))

        .def("search", [](Board &b, int depth) {
            Move m = b.search(depth);
            auto [from_row, from_col] = sq_to_rowcol(m.from_sq);
            auto [to_row, to_col]     = sq_to_rowcol(m.to_sq);

            from_row = 7 - from_row;
            to_row   = 7 - to_row;

            return py::make_tuple(from_row, from_col, to_row, to_col, promo_to_python(m.promotion));
        }, py::arg("depth"))

        .def("search_iterative", [](Board &b, int max_depth) {
            Move m = b.search_iterative(max_depth);
            auto [from_row, from_col] = sq_to_rowcol(m.from_sq);
            auto [to_row, to_col]     = sq_to_rowcol(m.to_sq);

            from_row = 7 - from_row;
            to_row   = 7 - to_row;

            return py::make_tuple(from_row, from_col, to_row, to_col, promo_to_python(m.promotion));
        }, py::arg("max_depth"))

        .def("search_nn", [](Board &b, int depth) {
            Move m = b.search_nn(depth);
            auto [from_row, from_col] = sq_to_rowcol(m.from_sq);
            auto [to_row, to_col]     = sq_to_rowcol(m.to_sq);

            from_row = 7 - from_row;
            to_row   = 7 - to_row;

            return py::make_tuple(from_row, from_col, to_row, to_col, promo_to_python(m.promotion));
        }, py::arg("depth"))

        .def("search_nn_experimental", [](Board &b, int depth) {
            Move m = b.search_nn_experimental(depth);
            auto [from_row, from_col] = sq_to_rowcol(m.from_sq);
            auto [to_row, to_col]     = sq_to_rowcol(m.to_sq);

            from_row = 7 - from_row;
            to_row   = 7 - to_row;

            return py::make_tuple(from_row, from_col, to_row, to_col, promo_to_python(m.promotion));
        }, py::arg("depth"))

        .def("push_position_hash", [](Board &b, uint64_t hash) {
            b.push_position_hash(hash);
        })

        .def("clear_game_history", [](Board &b) {
            b.clear_game_history();
        })

        .def("get_current_hash", [](Board &b) {
            return b.get_current_hash();
        });

    // Module-level functions
    m.def("init_book", [](const std::string& path) {
        poly_book = load_polyglot_book(path);
        std::cout << "Book loaded: " << poly_book.size() << " entries\n";
        return (int)poly_book.size();
    }, py::arg("path"));

    m.def("init_tb", [](const std::string& path) {
        int ok = tb_init(path.c_str());
        if (ok) {
            std::cout << "Syzygy TB loaded: " << TB_LARGEST
                      << "-piece tablebases found\n";
        } else {
            std::cout << "Syzygy TB failed to load from: " << path << "\n";
        }
        return ok;
    }, py::arg("path"));

    m.def("tb_largest", []() {
        return (int)TB_LARGEST;
    });
}






