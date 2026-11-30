import numpy as np
import time
from training import Trainer
from networks import AutoEncoder
from data import Dataset
from layers import LinearLayer
from plotting import *

SEED = 4
ACTS = ('leaky_relu', 'linear', 'leaky_relu', 'sigmoid')
LOSS = 'bce'
LR = 1e-2
BATCH_SIZE = 64
FIXED_EPOCHS = 100

def main():
    t0 = time.perf_counter()
    np.random.seed(SEED)
    
    dataset = Dataset(train_csv='homework2/THA2train.csv', val_csv='homework2/THA2validate.csv')
    #best from exA.py
    ae = AutoEncoder(acts=ACTS, init='zero', alpha=0.05)

    trainer = Trainer(model=ae, loss=LOSS, lr=LR, batch_size=BATCH_SIZE, max_epochs=500, capture_snapshots=True)
    trainer.train(dataset.train_x, dataset.val_x)
    
    dt = time.perf_counter() - t0
    print(f"Total Training time Elapsed: {dt:.3f}s")
    
    return dataset, trainer
    

def b1():
    dataset, trainer = main()
    
    _,outputs = trainer.model.forward_with_states(dataset.val_x)
   
    plot_loss_curves(trainer, save_path="homework2/figures/loss_curves_exB.png")
    plot_reconstructions_per_category(trainer.model, dataset.val_x, dataset.val_y, save_path="homework2/figures/reconstructions_exB.png")
    plot_mse_per_category(trainer.model, dataset.val_x, dataset.val_y, save_path="homework2/figures/mse_exB.png")
   

   
def b2():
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
    dataset = Dataset(train_csv='homework2/THA2train.csv', val_csv='homework2/THA2validate.csv')
    
    b2_results = {
        'best' : {'lr' : 1e-3, 'sigma_sq' : 0.2},
        'worst': {'lr' : 1e-1, 'sigma_sq' : 0.8}
    }
    
    for rank, params in b2_results.items():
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
        
        plot_layer_activations(
            trainer.model,
            trainer,
            dataset.val_x,
            dataset.val_y,
            title_prefix = f"{rank.capitalize()} Model",
            save_path = f"{FOLDER}activations_{rank}.png"
        )
    

if __name__ == '__main__':
    #b1()
    b2()
    #b3()
