import numpy as np
import time
from training import Trainer
from networks import AutoEncoder
from data import Dataset
from layers import LinearLayer
from plotting import *
import itertools

SEED = 4
ACTS = ('leaky_relu', 'linear', 'leaky_relu', 'sigmoid')
LOSS = 'bce'
LR = 1e-2
BATCH_SIZE = 64
FIXED_EPOCHS = 100

def b1():
    t0 = time.perf_counter()
    np.random.seed(SEED)
    
    dataset = Dataset(train_csv='homework2/THA2train.csv', val_csv='homework2/THA2validate.csv')
    #best from exA.py
    ae = AutoEncoder(acts=ACTS, init='zero', alpha=0.05)

    trainer = Trainer(model=ae, loss=LOSS, lr=LR, batch_size=BATCH_SIZE, max_epochs=500)
    trainer.train(dataset.train_x, dataset.val_x)
    
    dt = time.perf_counter() - t0
    print(f"Total Training time Elapsed: {dt:.3f}s")
   
    plot_loss_curves(trainer, save_path="homework2/figures/loss_curves_exB.png")
    plot_reconstructions_per_category(trainer.model, dataset.val_x, dataset.val_y, save_path="homework2/figures/reconstructions_exB.png")
    plot_mse_per_category(trainer.model, dataset.val_x, dataset.val_y, save_path="homework2/figures/mse_exB.png")
   

   
def b2():
    np.random.seed(SEED)
    dataset = Dataset(train_csv='homework2/THA2train.csv', val_csv='homework2/THA2validate.csv')
    
    lrs = [1e-5,1e-4,1e-3,1e-2,1e-1]
    sigma_sqs = [0,0.2,0.4,0.6,0.8,1]
    
    mse_grid = np.full((len(lrs), len(sigma_sqs)), np.nan, dtype=np.float64)

    for r, lr in enumerate(lrs):
        for c, sigma_sq in enumerate(sigma_sqs):
            np.random.seed(SEED)
            std = float(np.sqrt(sigma_sq))
            model = AutoEncoder(acts=ACTS, init="normal", init_std=std)
            
            trainer = Trainer(
                model=model,
                loss=LOSS,
                lr=lr,
                batch_size=BATCH_SIZE,
                early_stopping=False,
                max_epochs=FIXED_EPOCHS,
                verbose=False,
            )

            with np.errstate(over="ignore", invalid="ignore"):
                trainer.train(dataset.train_x, dataset.val_x)

            # Check for divergence in training loss, validation MSE, or model weights
            weights_finite = all(
                np.all(np.isfinite(l.weight)) and np.all(np.isfinite(l.bias))
                for l in model.layers
                if isinstance(l, LinearLayer)
            )

            if not trainer.has_diverged and weights_finite and len(trainer.history["val_mse"]) == FIXED_EPOCHS:
                final_val_mse = trainer.history["val_mse"][-1]
                if np.isfinite(final_val_mse):
                    mse_grid[r, c] = final_val_mse

            status = f"{mse_grid[r, c]:.5f}" if np.isfinite(mse_grid[r, c]) else "DIVERGED"
            print(f"lr={lr:<8g} | sigma^2={sigma_sq:<4.1f} -> Val MSE: {status}")
    
    def compute_mean_image_baseline(train_x: np.ndarray, val_x: np.ndarray) -> float:
        """Compute validation MSE of a trivial model predicting the mean training image."""
        mean_train_img = np.mean(train_x, axis=0, keepdims=True)
        return float(np.mean((val_x - mean_train_img) ** 2)) 

    baseline_mse = compute_mean_image_baseline(dataset.train_x, dataset.val_x)
    
    plot_lr_init_heatmap(mse_grid, lrs, sigma_sqs, baseline_mse)
   
def b3():
    np.random.seed(SEED)
    dataset = Dataset(train_csv='homework2/THA2train.csv', val_csv='homework2/THA2validate.csv')
    
    b2_params = {
        'best' : {'lr' : 1e-3, 'sigma_sq' : 0.2},
        'worst': {'lr' : 1e-1, 'sigma_sq' : 0.8}
    }
    
    results = {}
    
    for rank, params in b2_params.items():
        std = float(np.sqrt(params['sigma_sq']))
        
        model = AutoEncoder(acts=ACTS, init="normal", init_std=std)

        trainer = Trainer(
            model=model,
            loss=LOSS,
            lr=params['lr'],
            batch_size=BATCH_SIZE,
            early_stopping=False,
            max_epochs=FIXED_EPOCHS,
            verbose=False,
            capture_snapshots=True
        )
        
        trainer.train(dataset.train_x, dataset.val_x)
        results[rank] = {'trainer': trainer, 'model': trainer.model}
        
    for rank, params in b2_params.items():
        plot_layer_activations(
            results[rank]['model'],
            results[rank]['trainer'],
            dataset.val_x,
            dataset.val_y,
            title_prefix = f"{rank.capitalize()} B.2 Model",
            save_path = f"{FOLDER}activations_{rank}.png"
        )
        
    plot_pca_comparison(results['best']['model'], results['worst']['model'], dataset.val_x, dataset.val_y)





def b4():
    dataset = Dataset(train_csv='homework2/THA2train.csv', val_csv='homework2/THA2validate.csv')
    
    RUNS_PER_BOTTLENECK = 8
    MAX_EPOCHS = 60
    PATIENCE = 6
    
    rng = np.random.default_rng(SEED)

    bottlenecks = [4, 8, 16, 32, 64]
    depths = [1, 2]
    hidden_dims = [64, 128, 256]
    hidden_acts = ["relu", "leaky_relu", "tanh"]
    init = "mixed"
    losses = ["bce", "mse"]
    lrs = [1e-3, 5e-3, 1e-2, 5e-2]
    

    other_space = list(itertools.product(depths, hidden_dims, hidden_acts, losses, lrs))

    def _build_arch_and_acts(depth: int, hidden_dim: int, bottleneck: int, hidden_act: str):
        if depth == 1:
            arch = (784, hidden_dim, bottleneck, hidden_dim, 784)
            acts = (hidden_act, "linear", hidden_act, "sigmoid")
        elif depth == 2:
            inner = max(hidden_dim // 2, bottleneck)
            arch = (784, hidden_dim, inner, bottleneck, inner, hidden_dim, 784)
            acts = (hidden_act, hidden_act, "linear", hidden_act, hidden_act, "sigmoid")
        else:
            raise ValueError(f"Unsupported depth: {depth}")
        return arch, acts

    results = []
    diverged_count = 0
    best_res, worst_res = None, None
    best_model, worst_model = None, None

    total = len(bottlenecks) * RUNS_PER_BOTTLENECK
    run_idx = 0

    for z_dim in bottlenecks:
        chosen_indices = rng.choice(len(other_space), size=RUNS_PER_BOTTLENECK, replace=False)
        for ci in chosen_indices:
            run_idx += 1
            depth, h_dim, h_act, loss_name, lr = other_space[ci]
            arch, acts = _build_arch_and_acts(depth, h_dim, z_dim, h_act)

            np.random.seed(SEED)
            model = AutoEncoder(layers=arch, acts=acts, init=init)
            trainer = Trainer(
                model=model,
                loss=loss_name,
                lr=lr,
                batch_size=64,
                max_epochs=MAX_EPOCHS,
                patience=PATIENCE,
                early_stopping=True,
                verbose=False,
            )

            with np.errstate(over="ignore", invalid="ignore"):
                trainer.train(dataset.train_x, dataset.val_x)

            # Compute MSE directly on the restored checkpoint
            preds = model.forward(dataset.val_x)
            val_mse = float(np.mean((preds - dataset.val_x) ** 2))
            if trainer.has_diverged or not np.isfinite(val_mse):
                diverged_count += 1
                print(f"[{run_idx:>2}/{total}] z={z_dim:<2} d={depth} w={h_dim:<3} {h_act:<10} {loss_name} lr={lr:<5g} -> DIVERGED")
                continue

            best_ep = int(np.argmin(trainer.history["val_loss"])) + 1
            entry = {
                "bottleneck_size": z_dim,
                "depth": depth,
                "hidden_dim": h_dim,
                "hidden_act": h_act,
                "loss": loss_name,
                "lr": lr,
                "val_mse": val_mse,
                "best_epoch": best_ep,
                "epochs_run": len(trainer.history["train_loss"]),
                "history": trainer.history,
            }
            results.append(entry)

            if best_res is None or val_mse < best_res["val_mse"]:
                best_res, best_model = entry, model
            if worst_res is None or val_mse > worst_res["val_mse"]:
                worst_res, worst_model = entry, model

            print(
                f"[{run_idx:>2}/{total}] z={z_dim:<2} d={depth} w={h_dim:<3} {h_act:<10} "
                f"{loss_name} lr={lr:<5g} | ep={entry['epochs_run']:>2} | val_mse={val_mse:.5f}"
            )

    print(f"\nCompleted {len(results)} valid runs ({diverged_count} diverged).")
    print(f"Best  Val MSE: {best_res['val_mse']:.5f} -> { {k: v for k, v in best_res.items() if k != 'history'} }")
    print(f"Worst Val MSE: {worst_res['val_mse']:.5f} -> { {k: v for k, v in worst_res.items() if k != 'history'} }")

    plot_parallel_coordinates(results)
    plot_b4_best_worst_losses(best_res, worst_res)
    plot_b4_best_worst_recons(best_model, worst_model, dataset.val_x, dataset.val_y)
    

if __name__ == '__main__':
    #b1()
    #b2()
    #b3()
    b4()
