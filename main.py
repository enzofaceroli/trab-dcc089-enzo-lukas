import os
import torch
from etapas.e1_dataset import build_dataset, dataset_sheet, dataset_stats, plot_dataset_samples, get_dataset
from etapas.e2_split import create_and_save_split, verify_no_leakage, split_summary
from etapas.e3_normalization import fit_and_save_normalization, verify_roundtrip_normalization, get_normalized_data
from etapas.e4_models import MLPBaseline, build_fno, count_parameters
from etapas.e5_tuning import run_optuna_study, get_top_trials_table, plot_tuning_history

from utils.plots import plot_test_error_cases, plot_error_histogram, plot_training_curves
from utils.evaluate import load_test_set, evaluate_on_test, build_metrics_table
from utils.train import train

H5_PATH = "darcy_flow_2d_32x32.h5"
SEED = 42
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if __name__ == "__main__":
    # --- ETAPA 1: CONJUNTO DE DADOS ---
    if not os.path.exists(H5_PATH):
        build_dataset(h5_path=H5_PATH, n_samples=1000)
        dataset_sheet(h5_path=H5_PATH)
        dataset_stats(h5_path=H5_PATH)
        plot_dataset_samples(h5_path=H5_PATH, save_path="etapa1_amostras_darcy.png")

        # --- ETAPA 2: DIVISÃO ---
        create_and_save_split(h5_path=H5_PATH, seed=SEED)
        verify_no_leakage(h5_path=H5_PATH)
        split_summary(h5_path=H5_PATH)

        # --- ETAPA 3: NORMALIZAÇÃO ---
        fit_and_save_normalization(h5_path=H5_PATH)
        verify_roundtrip_normalization(h5_path=H5_PATH)
        norm_data = get_normalized_data(h5_path=H5_PATH)

        # --- ETAPA 4: ARQUITETURA E BASELINE ---
        mlp_baseline = MLPBaseline().to(device)
        fno_preview = build_fno(n_modes=12, hidden_channels=32, n_layers=4).to(device)

        print(f"Parâmetros treináveis — Baseline MLP: {count_parameters(mlp_baseline):,}")
        print(f"Parâmetros treináveis — FNO2d (configuração base): {count_parameters(fno_preview):,}")

        del mlp_baseline, fno_preview
        
        # --- ETAPA 5: ESTUDO DE HIPERPARÂMETROS ---
        study = run_optuna_study(
            a_train_norm=norm_data["a_train_norm"],
            u_train_norm=norm_data["u_train_norm"],
            a_val_norm=norm_data["a_val_norm"],
            u_val_norm=norm_data["u_val_norm"],
            device=device,
            seed=SEED,
            n_trials=20,
            epocas=50,
        )

        top5_df = get_top_trials_table(study, top_n=5)
        print(top5_df.to_string(index=False))

        plot_tuning_history(study, save_path="etapa5_historico_optuna.png")

        best_params = study.best_params
        print("Configuração escolhida:", best_params)
        
        # --- ETAPA 6: TREINO FINAL E AVALIAÇÃO NO TESTE ---
        best_params = study.best_params

        fno_final = build_fno(
            n_modes=best_params["n_modes"],
            hidden_channels=best_params["hidden_channels"],
            n_layers=best_params["n_layers"],
            dropout=best_params["dropout"],
        )
        res_treino_fno = train(
            modelo=fno_final,
            x_treino=norm_data["a_train_norm"],
            y_treino=norm_data["u_train_norm"],
            x_validacao=norm_data["a_val_norm"],
            y_validacao=norm_data["u_val_norm"],
            epocas=150,
            batch_size=best_params["batch_size"],
            lr=best_params["lr"],
            weight_decay=best_params["weight_decay"],
            semente=SEED,
            dispositivo=device,
        )

        mlp_final = MLPBaseline()
        res_treino_mlp = train(
            modelo=mlp_final,
            x_treino=norm_data["a_train_norm"],
            y_treino=norm_data["u_train_norm"],
            x_validacao=norm_data["a_val_norm"],
            y_validacao=norm_data["u_val_norm"],
            epocas=150,
            batch_size=32,
            lr=1e-3,
            weight_decay=1e-4,
            semente=SEED,
            dispositivo=device,
        )

        plot_training_curves(res_treino_fno["historico"], title_prefix="FNO2d", save_path="etapa6_curvas_fno.png")
        plot_training_curves(res_treino_mlp["historico"], title_prefix="Baseline MLP", save_path="etapa6_curvas_mlp.png")

        a_test, u_test = load_test_set(h5_path=H5_PATH)
        eval_fno = evaluate_on_test(res_treino_fno["modelo"], a_test, u_test, device=device)
        eval_mlp = evaluate_on_test(res_treino_mlp["modelo"], a_test, u_test, device=device)

        tabela_teste = build_metrics_table({"FNO2d": eval_fno, "Baseline MLP": eval_mlp})
        print(tabela_teste.to_string(index=False))

        plot_test_error_cases(u_test, eval_fno["u_pred"], eval_fno["epsilon_k"], save_path="etapa6_casos_teste.png")
        plot_error_histogram(eval_fno["epsilon_k"], eval_mlp["epsilon_k"], save_path="etapa6_histograma_erro.png")