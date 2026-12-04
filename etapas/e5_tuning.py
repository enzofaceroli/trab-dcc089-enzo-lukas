import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import optuna
from optuna.samplers import TPESampler

from etapas.e4_models import build_fno
from utils.train import train

def run_optuna(a_train_norm, u_train_norm, a_val_norm, u_val_norm, device, seed=42, n_trials=20, epocas=50):
    def objective(trial):
        params = {
            "n_modes": trial.suggest_categorical(
                "n_modes", [4, 8, 12, 16]
            ),
            "hidden_channels": trial.suggest_categorical(
                "hidden_channels", [16, 32, 64]
            ),
            "n_layers": trial.suggest_int(
                "n_layers", 2, 5
            ),
            "batch_size": trial.suggest_categorical(
                "batch_size", [8, 16, 32]
            ),
            "lr": trial.suggest_float(
                "lr", 1e-4, 1e-2, log=True
            ),
            "weight_decay": trial.suggest_float(
                "weight_decay", 1e-6, 1e-3, log=True
            ),
            "dropout": trial.suggest_float(
                "dropout", 0.0, 0.3
            )
        }

        torch.manual_seed(seed)
        np.random.seed(seed)

        modelo = build_fno(
            n_modes=params["n_modes"],
            hidden_channels=params["hidden_channels"],
            n_layers=params["n_layers"],
            dropout=params["dropout"]
        )

        resultado = train(
            modelo=modelo,
            x_treino=a_train_norm,
            y_treino=u_train_norm,
            x_validacao=a_val_norm,
            y_validacao=u_val_norm,
            epocas=epocas,
            batch_size=params["batch_size"],
            lr=params["lr"],
            weight_decay=params["weight_decay"],
            semente=seed,
            dispositivo=device
        )

        trial.set_user_attr(
            "melhor_epoca", resultado["melhor_epoca"]
        )

        perda = resultado["melhor_perda"]

        del resultado, modelo

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return perda

    sampler = TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    return study

def get_top_trials_table(study, top_n=5):
    df = study.trials_dataframe()
    df = df[df["state"] == "COMPLETE"].sort_values("value", ascending=True).head(top_n)

    cols = ["number", "value", "user_attrs_melhor_epoca"] + [
        c for c in df.columns if c.startswith("params_")
    ]
    tabela = df[cols].copy()
    tabela.columns = [
        c.replace("params_", "").replace("user_attrs_", "") for c in tabela.columns
    ]
    tabela = tabela.rename(columns={"number": "trial", "value": "val_loss"})
    return tabela.reset_index(drop=True)

def plot_tuning_history(study, save_path="etapa5_historico_optuna.png"):
    trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    numeros = [t.number for t in trials]
    valores = [t.value for t in trials]
    melhor_acumulado = np.minimum.accumulate(valores)

    plt.figure(figsize=(8, 4))
    plt.scatter(numeros, valores, label="Perda de validação por tentativa", alpha=0.8)
    plt.plot(numeros, melhor_acumulado, color="red", linestyle="--", label="Melhor perda acumulada")
    plt.yscale("log")
    plt.xlabel("Tentativa (Trial)")
    plt.ylabel("Melhor perda na validação")
    plt.title("Histórico da Busca de Hiperparâmetros (Optuna)")
    plt.grid(True, which="both", linestyle=":", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()