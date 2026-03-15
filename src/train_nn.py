import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import chess
import chess.engine
import os
import time
import json
import random

# ── Paths ─────────────────────────────────────────────────────────────────────
SRC_FOLDER     = os.path.dirname(os.path.abspath(__file__))
SHARD_DIRS     = [
    os.path.join(SRC_FOLDER, "shards"),
    os.path.join(SRC_FOLDER, "shards_friend"),
]
MODEL_LATEST  = os.path.join(SRC_FOLDER, "eval_model_latest.pt")
MODEL_TO_LOAD = os.path.join(SRC_FOLDER, "eval_model_latest.pt")

ONNX_PATH      = r"C:\Users\Moham\Downloads\Chess AI\src\cppengine\eval.onnx"
STOCKFISH_PATH = os.path.join(SRC_FOLDER, "stockfish.exe")
LOG_FILE       = os.path.join(SRC_FOLDER, "training_log.json")

# neural network training:
#each neuron takes numerical inputs applies weights adds a bias then passes results throught Relu
# in chess case my nn takes input as chess position represented as numbers
# nn transforms those numbers through layer and outputs a predicted eval 
# the nn learns by adjusting its weights so that its predictions get closer to stockfish eval

# ── Board → tensor ────────────────────────────────────────────────────────────
def board_to_tensor(board: chess.Board):
    x = np.zeros(768, dtype=np.float32)
    pieces = {chess.PAWN:0, chess.KNIGHT:1, chess.BISHOP:2,
              chess.ROOK:3, chess.QUEEN:4, chess.KING:5}
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece:
            idx = pieces[piece.piece_type] + (0 if piece.color else 6)
            x[idx * 64 + square] = 1.0
    stm = 1.0 if board.turn == chess.WHITE else 0.0
    return x, stm

# ── Neural Network — exact same architecture as before ────────────────────────
class EvalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(769, 256), #input layer 769 , first hidden layer 256 neurons #each of 256 neurons see all 769 inputs
            nn.ReLU(),
            nn.Linear(256, 64),#second hidden layer 64 neurons
            nn.ReLU(),
            nn.Linear(64, 1),#output layer one neuron
        )
        # a neuron in a linear layer computes z=w1x1 +..wnxn
        #then for hidden layer i compute Relu(z) = max(0,z)
        #each neuron learns to respond to certain patterns in the input

    def forward(self, x, stm):
        return self.net(torch.cat([x, stm], dim=1))#combine
    
    #input layer= raw board facts e.g where pieces are
    #hidden layer 1= pattern detectors
    #hidden layer 3= more abstract combinations
    #output layer= final eval score

# ── Load all shards from multiple directories ─────────────────────────────────
def load_all_shards(shard_dirs):
    all_shards = []
    for shard_dir in shard_dirs:
        if not os.path.exists(shard_dir):
            continue
        shards = [os.path.join(shard_dir, f)
                  for f in os.listdir(shard_dir) if f.endswith(".pt")]
        all_shards.extend(shards)
        print(f"  {len(shards)} shards in {shard_dir}")
    
    # Filter to only clean shards (generated with proper filters)
    all_shards = [s for s in all_shards 
                  if int(os.path.basename(s).split('_')[1].split('.')[0]) >= 33]
    
    print(f"  Total clean shards: {len(all_shards)}")
    return sorted(all_shards)

# ── Training ──────────────────────────────────────────────────────────────────
def train_from_shards(model, shard_dirs, epochs=3, lr=3e-4):
    all_shards = load_all_shards(shard_dirs)
    if not all_shards:
        print("No shards found!")
        return

    optimizer  = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4) # this is how we define network weight updates with weight_decay=1e-4
    #adamw updates model parameters by computing gradient, compute first and second moment estimate of gradients and scale learning rates
    scheduler  = CosineAnnealingLR(optimizer, T_max=len(all_shards) * epochs) # gradually change learning over training move quicly over training early and then fine tune the weights
    criterion  = nn.HuberLoss(delta=0.1) # this measures how wrong our nn predictions are compared to stockfish
    best_loss  = float('inf')#keeps track of our best run through the shards

    for epoch in range(epochs):#one pass through our shards
        print(f"\n═══ Epoch {epoch+1}/{epochs} ═══")
        random.shuffle(all_shards)
        epoch_loss    = 0.0
        epoch_batches = 0

        for shard_path in all_shards:
            try:
                try:
                    data = torch.load(shard_path, weights_only=True)
                except Exception:
                    data = torch.load(shard_path)

                X   = data["X"] # extract data x is board representation
                STM = data["STM"] # side to move
                Y   = data["Y"] # target eval tensor

                dataset = torch.utils.data.TensorDataset(X, STM, Y)
                loader  = torch.utils.data.DataLoader(
                    dataset, batch_size=512, shuffle=True, num_workers=0
                ) # combines the tensor so each training example i x,stm.y

                shard_loss = 0.0
                for x, stm, y in loader:
                    optimizer.zero_grad() # clear old gradients before computing new ones
                    pred = model(x, stm) # pass the batch to nn to produce predictions
                    loss = criterion(pred, y) # compare predicted eval with stockfish eval
                    loss.backward() # compute back propogation we see how each parameter contributed to the error and calc
                    #gradeint for all weights and biases this is where the nn learns
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) #clip gradient so it is not too large and cause unstable updates
                    optimizer.step()#update weight and biases usiing gradients
                    scheduler.step()#updates learning rate according to cosine schedule
                    shard_loss    += loss.item()
                    epoch_loss    += loss.item()
                    epoch_batches += 1
                    #summary:nn sees a batch of board positions predicts eval
                    #we compare prediction with stockfish and compute error
                    # this error is turned into gradeints
                    #weights are adjusted to reduce future error

                avg = shard_loss / len(loader)
                print(f"  {os.path.basename(shard_path)} | loss {avg:.4f} | lr {scheduler.get_last_lr()[0]:.6f}")

            except Exception as e:
                print(f"  Error loading {shard_path}: {e}")
                continue

        avg_epoch_loss = epoch_loss / max(epoch_batches, 1)
        print(f"\nEpoch {epoch+1} avg loss: {avg_epoch_loss:.4f}")

        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            save_model(model)
            print(f"New best: {best_loss:.4f} — saved")
        else:
            print(f"No improvement ({avg_epoch_loss:.4f} vs best {best_loss:.4f}) — not saved")

    print(f"\nTraining complete. Best loss: {best_loss:.4f}")

# ── Save model + ONNX ─────────────────────────────────────────────────────────
def save_model(model, keep_backups=3):
    for i in reversed(range(1, keep_backups)):
        pt_old   = os.path.join(SRC_FOLDER, f"eval_model_backup_{i}.pt")
        pt_new   = os.path.join(SRC_FOLDER, f"eval_model_backup_{i+1}.pt")
        onnx_old = os.path.join(SRC_FOLDER, f"eval_backup_{i}.onnx")
        onnx_new = os.path.join(SRC_FOLDER, f"eval_backup_{i+1}.onnx")
        if os.path.exists(pt_old):   os.replace(pt_old,   pt_new)
        if os.path.exists(onnx_old): os.replace(onnx_old, onnx_new)

    if os.path.exists(MODEL_LATEST):
        os.replace(MODEL_LATEST,
                   os.path.join(SRC_FOLDER, "eval_model_backup_1.pt"))

    torch.save(model.state_dict(), MODEL_LATEST)  # saves to eval_model_new_latest.pt
   

    dummy_x   = torch.randn(1, 768)
    dummy_stm = torch.tensor([[1.0]])
    model.eval()
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_x, dummy_stm),
            ONNX_PATH,
            input_names=["board", "stm"],
            output_names=["eval"],
            opset_version=17,
            dynamic_axes={
                "board": {0: "batch"},
                "stm":   {0: "batch"},
                "eval":  {0: "batch"},
            },
            do_constant_folding=True,
            export_params=True,
            keep_initializers_as_inputs=False,
            dynamo=False  # ← forces single file, no .data split
        )
    model.train()
    print(f"Saved model + ONNX")

# ── Sanity check ──────────────────────────────────────────────────────────────
def compare_net_vs_stockfish(model, board: chess.Board, depth=6):# just to see network is producing sensible ouputs
    x, stm = board_to_tensor(board)
    x_t    = torch.tensor([x],     dtype=torch.float32)
    stm_t  = torch.tensor([[stm]], dtype=torch.float32)
    with torch.no_grad():
        nn_eval = model(x_t, stm_t).item()

    engine  = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    info    = engine.analyse(board, chess.engine.Limit(depth=depth))
    sf_eval = info["score"].white().score(mate_score=100000) or 0
    engine.quit()

    error = abs(nn_eval * 1000 - sf_eval)
    print(f"SF: {sf_eval:+d}cp | NN: {nn_eval*1000:+.0f}cp | Error: {error:.0f}cp")
    return sf_eval, nn_eval, error

# ── Log ───────────────────────────────────────────────────────────────────────
def log_progress(sf_eval, nn_eval, error):
    log = []
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE) as f:
            log = json.load(f)
    log.append({
        "timestamp":      int(time.time()),
        "stockfish_eval": sf_eval,
        "nn_eval":        nn_eval * 1000,
        "error":          error,
    })
    with open(LOG_FILE, "w") as f:
        json.dump(log, f, indent=2)
    print(f"Logged ({len(log)} entries)")

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = EvalNet()

    if os.path.exists(MODEL_TO_LOAD):
        print(f"Loading {MODEL_TO_LOAD}...")
        try:
            model.load_state_dict(
                torch.load(MODEL_TO_LOAD, weights_only=True))
            print("Loaded successfully — continuing training.")
        except Exception as e:
            print(f"Could not load model ({e}) — starting fresh.")
    else:
        print("No backup model found — starting fresh.")

    model.train()
    train_from_shards(model, SHARD_DIRS, epochs=3, lr=3e-4)

    model.eval()
    sf_eval, nn_eval, error = compare_net_vs_stockfish(model, chess.Board())
    log_progress(sf_eval, nn_eval, error)