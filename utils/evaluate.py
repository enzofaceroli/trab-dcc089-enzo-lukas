import time
import h5py
import numpy as np
import pandas as pd
import torch

from etapas.e3_normalization import normalize_a, denormalize_u

def load_test_set(h5_path="darcy_flow_2d_32x32.h5"):
    """
    Carrega o conjunto de teste (chamado uma única vez na Etapa 6).
    """
    with h5py.File(h5_path, "r") as f:
        test_idx = f["split/test_idx"][:]
        a_test = f["a"][test_idx]
        u_test = f["u"][test_idx]

    return a_test, u_test

def compute_physical_metrics(u_ref, u_pred):
    """
    Calcula as métricas da Seção 4 na escala física:
    MAE, RMSE, R², Erro Máximo, e média/mediana do erro relativo L2 (epsilon_k).
    """
    K = u_ref.shape[0]
    y_flat = u_ref.reshape(K, -1)
    y_hat_flat = u_pred.reshape(K, -1)

    diff = y_flat - y_hat_flat
    abs_diff = np.abs(diff)

    mae = float(np.mean(abs_diff))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    max_err = float(np.max(abs_diff))

    y_mean = np.mean(y_flat)
    ss_res = np.sum(diff ** 2)
    ss_tot = np.sum((y_flat - y_mean) ** 2)
    r2 = float(1.0 - (ss_res / ss_tot))

    # Erro relativo L2 por amostra k: ||y_k - y_hat_k||_2 / ||y_k||_2
    norm_diff = np.linalg.norm(diff, axis=1)
    norm_ref = np.linalg.norm(y_flat, axis=1)
    epsilon_k = norm_diff / norm_ref

    eps_mean = float(np.mean(epsilon_k))
    eps_median = float(np.median(epsilon_k))

    return {
        "metrics": {
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "Erro_Max": max_err,
            "Rel_L2_Mean": eps_mean,
            "Rel_L2_Median": eps_median,
        },
        "epsilon_k": epsilon_k,
    }

def evaluate_on_test(modelo, a_test, u_test, device, batch_size=32):
    """
    Executa a inferência no teste, mede o tempo por amostra e calcula as métricas físicas.
    """
    modelo = modelo.to(device)
    modelo.eval()

    a_test_norm = torch.as_tensor(normalize_a(a_test), dtype=torch.float32)
    n_samples = len(a_test_norm)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    inicio = time.perf_counter()

    preds_norm = []
    with torch.no_grad():
        for i in range(0, n_samples, batch_size):
            xb = a_test_norm[i:i + batch_size].to(device)
            preds_norm.append(modelo(xb).cpu())

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    tempo_total_inf = time.perf_counter() - inicio
    tempo_por_amostra = tempo_total_inf / n_samples

    u_pred_norm = torch.cat(preds_norm, dim=0).numpy()
    u_pred_fisico = denormalize_u(u_pred_norm)

    res = compute_physical_metrics(u_ref=u_test, u_pred=u_pred_fisico)
    res["metrics"]["Tempo_Inferencia_ms"] = tempo_por_amostra * 1000.0
    res["u_pred"] = u_pred_fisico
    res["tempo_total_inf"] = tempo_total_inf
    res["tempo_por_amostra"] = tempo_por_amostra

    return res

def build_metrics_table(results_dict):
    """
    Monta DataFrame comparando FNO e Baseline na escala física.
    results_dict: {"FNO2d": res_fno, "MLPBaseline": res_mlp}
    """
    rows = []
    for nome_modelo, res in results_dict.items():
        row = {"Modelo": nome_modelo}
        row.update(res["metrics"])
        rows.append(row)

    return pd.DataFrame(rows)