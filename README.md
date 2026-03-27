# Neural Network Chess Engine

## Overview

This project is a chess engine that combines classical search techniques with a neural-network-based evaluation function.

The system includes:

- a Python-based chess interface and game logic
- a C++ engine backend for fast search
- a neural network trained on Stockfish-labelled positions and later refined with self-play data
- opening-book support for the early game
- 5-piece Syzygy tablebase support for perfect play in endgames

The main goal of the project is to investigate whether a lightweight neural network can be integrated into a traditional alpha-beta search engine to produce a reasonably strong chess-playing system.

---

## Main Features

- Bitboard-based board representation in the C++ engine
- Alpha-beta / negamax search with iterative deepening
- Quiescence search
- Transposition table support
- Opening book support
- 5-piece tablebase probing
- Neural-network evaluation exported to ONNX and used inside the C++ engine
- Python scripts for dataset generation and neural-network training

---

## Repository Structure

### Python-side files
- `main2.py` – main Python entry point used to run the game
- `board2.py` – Python board logic
- `game.py`, `piece.py`, `move.py`, `square.py`, etc. – supporting Python chess/GUI logic
- `pgn_to_shards.py` – converts PGN games into training shards
- `train_nn.py` – trains the neural network from shard data
- `export_onnx.py` – exports the trained neural network to ONNX
- `ai.py` – Python/C++ engine bridge and AI-related logic
- `self_play.py` – generates self-play data for later refinement
- `selfplay_trainnn.py` – continues neural-network training using self-play data


### C++ engine
Located in `cppengine/`

Important files include:
- `engine.cpp` – main engine implementation
- `engine.h` – engine declarations and data structures
- `pybind_module.cpp` – Python/C++ binding layer
- `tbprobe.c`, `tbchess.c`, `tbprobe.h`, `tbconfig.h` – tablebase support
- `polyglot_keys.h` – opening-book related support
- `eval.onnx` – exported neural-network model used by the C++ engine

### Assets
- `assets/images/...` – piece images
- `assets/sounds/...` – move/capture sounds

---

## Neural Network

The neural evaluator is a lightweight feedforward neural network trained on Stockfish-labelled positions.

### Input representation
- 768 board features:
  - 12 piece planes × 64 squares
- plus side-to-move as an additional scalar

### Model role
The network predicts a scalar position evaluation, which is used as the engine’s main learned evaluator during search.

### Training pipeline
1. PGN games are converted into shard files
2. Positions are sampled and labelled using Stockfish
3. The neural network is trained on these labelled positions
4. The trained model is exported to ONNX
5. The C++ engine loads the ONNX model for inference

---

## Search and Evaluation Design

The engine uses a hybrid design:

- **opening book** for the opening phase
- **neural network** for midgame evaluation
- **tablebases** for perfect 5-piece endgames

This allows the system to use the most appropriate tool for each phase of the game.

---

## Files Included in the Repository

This repository focuses on the core project artifacts needed to understand and assess the system, including:

- source code
- model export code
- selected trained model files
- scripts for data generation and training
- assets required to run the project

Large generated artifacts and third-party binaries are intentionally excluded where appropriate.

---

## Model Artifacts

The repository includes the final deployed ONNX evaluator used by the C++ engine:

- `cppengine/eval.onnx` – final ONNX model loaded by the engine during search

It also includes the corresponding final PyTorch checkpoint:

- `eval_model_latest.pt` – final trained PyTorch model used as the source for ONNX export

This reflects the separation between training and deployment in the project: models are trained in PyTorch and then exported to ONNX for inference inside the C++ engine.

---

## Files Excluded from the Repository

To keep the repository focused and readable, the following are not included:

- large training shard datasets
- Python cache files
- compiled C++ build artifacts
- third-party binaries such as Stockfish
- opening-book binaries
- temporary/debug files

These are excluded because they are generated files, external dependencies, or large data artifacts rather than core project source materials.

---

## Demonstration Scripts

- `endgame_puzzles.py` – curated tactical and endgame showcase positions solved through the engine pipeline
- `main2.py` – normal GUI play against the engine

---

## Running the Project

The main GUI can be launched with:
python main2.py
This assumes that the cpp_engine extension has already been built successfully and that the required local resources, such as the ONNX model and any configured opening-book or tablebase paths, are available.
