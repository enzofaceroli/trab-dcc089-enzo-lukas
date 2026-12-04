import h5py
import numpy as np

# Variáveis globais para manter suas funções exatas funcionando
a_mean, a_std = None, None
u_mean, u_std = None, None

def fit_and_save_normalization(h5_path="darcy_flow_2d_32x32.h5"):
    """
    Exigência 3.1 e 3.2: Calcula médias e desvios apenas no treino,
    define os parâmetros globais e salva no grupo 'normalization' do HDF5.
    """
    global a_mean, a_std, u_mean, u_std

    with h5py.File(h5_path, "r") as f:
        train_idx = f["split/train_idx"][:]
        a_train = f["a"][train_idx]
        u_train = f["u"][train_idx]

    a_mean, a_std = float(a_train.mean()), float(a_train.std())
    u_mean, u_std = float(u_train.mean()), float(u_train.std())

    with h5py.File(h5_path, "a") as f:
        if "normalization" in f:
            del f["normalization"]
        norm_grp = f.create_group("normalization")
        norm_grp.attrs["metodo"] = (
            "Padronizacao z-score global por variavel (calculada apenas no treino): "
            "a(x,y) e u(x,y) tem escalas fisicas distintas e distribuicoes bem comportadas, "
            "tornando o z-score ideal para estabilizar os gradientes sem distorcer os campos."
        )
        norm_grp.attrs["a_mean"] = a_mean
        norm_grp.attrs["a_std"] = a_std
        norm_grp.attrs["u_mean"] = u_mean
        norm_grp.attrs["u_std"] = u_std

    print("\n=== NORMALIZAÇÃO (ETAPA 3) ===")
    print(f"Estatísticas (treino) -> a: mean={a_mean:.6f}, std={a_std:.6f} | u: mean={u_mean:.6f}, std={u_std:.6f}")

def normalize_a(x):
    return (x - a_mean) / a_std

def denormalize_a(x_norm):
    return x_norm * a_std + a_mean

def normalize_u(y):
    return (y - u_mean) / u_std

def denormalize_u(y_norm):
    return y_norm * u_std + u_mean

def verify_roundtrip_normalization(h5_path="darcy_flow_2d_32x32.h5"):
    """
    Exigência 3.3: Verifica que normalizar e desnormalizar o treino devolve
    os dados originais a menos de erro de arredondamento.
    """
    with h5py.File(h5_path, "r") as f:
        train_idx = f["split/train_idx"][:]
        a_train = f["a"][train_idx]
        u_train = f["u"][train_idx]

    a_train_norm = normalize_a(a_train)
    u_train_norm = normalize_u(u_train)

    err_a = np.max(np.abs(denormalize_a(a_train_norm) - a_train))
    err_u = np.max(np.abs(denormalize_u(u_train_norm) - u_train))

    assert err_a < 1e-5, f"Erro de reconstrução alto em a: {err_a}"
    assert err_u < 1e-5, f"Erro de reconstrução alto em u: {err_u}"

    print(f"Verificação de ida e volta -> erro máx a: {err_a:.2e} | erro máx u: {err_u:.2e}")

def get_normalized_data(h5_path="darcy_flow_2d_32x32.h5"):
    """
    Função utilitária para carregar treino e validação normalizados (mantendo o teste fechado).
    """
    with h5py.File(h5_path, "r") as f:
        train_idx = f["split/train_idx"][:]
        val_idx = f["split/val_idx"][:]

        a_train = f["a"][train_idx]
        u_train = f["u"][train_idx]
        a_val = f["a"][val_idx]
        u_val = f["u"][val_idx]

    return {
        "a_train_norm": normalize_a(a_train),
        "u_train_norm": normalize_u(u_train),
        "a_val_norm": normalize_a(a_val),
        "u_val_norm": normalize_u(u_val),
    }