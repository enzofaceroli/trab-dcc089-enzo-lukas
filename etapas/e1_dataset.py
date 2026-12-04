import os
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from neuralop.data.datasets import load_darcy_flow_small

def build_dataset(h5_path="darcy_flow_2d_32x32.h5", n_samples=1000):
    """
    Exigência 1.1: Obtém os pares entrada/saída e salva em HDF5 com metadados.
    """
    train_loader, _, _ = load_darcy_flow_small(
        n_train=n_samples,
        batch_size=32,
        test_resolutions=[32],
        n_tests=[1],
        test_batch_sizes=[1],
        encode_input=False,
        encode_output=False
    )

    a_all = train_loader.dataset.x.numpy().astype(np.float32)
    u_all = train_loader.dataset.y.numpy().astype(np.float32)
    n_total = a_all.shape[0]

    with h5py.File(h5_path, "w") as f:
        f.create_dataset("a", data=a_all, compression="gzip")
        f.create_dataset("u", data=u_all, compression="gzip")

        # Metadados obrigatórios da ficha do conjunto
        f.attrs["titulo"] = "Darcy Flow 2D (subconjunto 32x32)"
        f.attrs["origem"] = "Conjunto publico Darcy 2D do FNO (biblioteca neuraloperator / Zenodo)"
        f.attrs["equacao"] = "-div(a(x,y) * grad(u(x,y))) = f(x,y) em (0,1)^2, u = 0 na fronteira"
        f.attrs["termo_fonte"] = "f(x,y) = 1.0 (constante)"
        f.attrs["dominio"] = "[0, 1] x [0, 1]"
        f.attrs["malha"] = "Grade regular cartesiana 32 x 32 (dx = dy = 1/31)"
        f.attrs["variavel_entrada"] = "a(x,y): campo de permeabilidade (adimensional)"
        f.attrs["variavel_saida"] = "u(x,y): campo de pressao estacionario (adimensional)"
        f.attrs["parametros_variaveis"] = (
            f"Permeabilidade a(x,y) gerada por campo gaussiano limiarizado "
            f"na faixa [{a_all.min():.4f}, {a_all.max():.4f}]"
        )
        f.attrs["num_amostras"] = int(n_total)
        f.attrs["justificativa_amostras"] = (
            "1000 pares entrada/saida: quantidade padrao do subconjunto publico "
            "neuraloperator, suficiente para capturar a variabilidade espacial 2D em grade 32x32."
        )
        f.attrs["shape_entrada"] = str(a_all.shape)
        f.attrs["shape_saida"] = str(u_all.shape)
        f.attrs["formato"] = "HDF5 (.h5) com compressao gzip"
        f.attrs["citacao"] = (
            "Li, Z. et al. Fourier Neural Operator for Parametric Partial "
            "Differential Equations. ICLR, 2021. Zenodo: 10.5281/zenodo.12784353"
        )

    tamanho_mb = os.path.getsize(h5_path) / (1024 ** 2)
    with h5py.File(h5_path, "a") as f:
        f.attrs["tamanho_disco_mb"] = round(tamanho_mb, 3)

    print(f"Arquivo salvo: {h5_path} ({tamanho_mb:.2f} MB)")

def dataset_sheet(h5_path="darcy_flow_2d_32x32.h5"):
    """
    Exigência 1.2: Exibe a ficha completa do conjunto a partir dos atributos do HDF5.
    """
    with h5py.File(h5_path, "r") as f:
        print("=== FICHA DO CONJUNTO (METADADOS HDF5) ===")
        for k, v in f.attrs.items():
            print(f"{k}: {v}")

def dataset_stats(h5_path="darcy_flow_2d_32x32.h5"):
    """
    Exigência 1.3: Calcula e exibe estatísticas básicas (mínimo, máximo, média e desvio).
    """
    with h5py.File(h5_path, "r") as f:
        a_data = f["a"][:]
        u_data = f["u"][:]

    stats = pd.DataFrame({
        "Variável": ["Permeabilidade a(x,y) [adimensional]", "Pressão u(x,y) [adimensional]"],
        "Mínimo": [a_data.min(), u_data.min()],
        "Máximo": [a_data.max(), u_data.max()],
        "Média": [a_data.mean(), u_data.mean()],
        "Desvio Padrão": [a_data.std(), u_data.std()],
    })
    print("\n=== ESTATÍSTICAS BÁSICAS ===")
    print(stats.to_string(index=False))
    return stats

def plot_dataset_samples(h5_path="darcy_flow_2d_32x32.h5", save_path="etapa1_amostras_darcy.png", indices=(0, 1, 2)):
    """
    Exigência 1.4: Gera figura com algumas amostras (entrada e saída lado a lado).
    """
    with h5py.File(h5_path, "r") as f:
        a_data = f["a"][:]
        u_data = f["u"][:]

    fig, axes = plt.subplots(len(indices), 2, figsize=(7, 3 * len(indices)))
    for row, idx in enumerate(indices):
        im0 = axes[row, 0].imshow(a_data[idx, 0], cmap="viridis", origin="lower", extent=[0, 1, 0, 1])
        axes[row, 0].set_title(f"Amostra {idx} — Entrada a(x,y)")
        axes[row, 0].set_xlabel("x")
        axes[row, 0].set_ylabel("y")
        plt.colorbar(im0, ax=axes[row, 0], fraction=0.046, pad=0.04)

        im1 = axes[row, 1].imshow(u_data[idx, 0], cmap="magma", origin="lower", extent=[0, 1, 0, 1])
        axes[row, 1].set_title(f"Amostra {idx} — Saída u(x,y)")
        axes[row, 1].set_xlabel("x")
        axes[row, 1].set_ylabel("y")
        plt.colorbar(im1, ax=axes[row, 1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()

def get_dataset(h5_path="darcy_flow_2d_32x32.h5"):
    """
    Função utilitária para carregar os tensores a e u do HDF5 nas etapas seguintes.
    """
    if not os.path.exists(h5_path):
        build_dataset(h5_path=h5_path)

    with h5py.File(h5_path, "r") as f:
        a_all = f["a"][:]
        u_all = f["u"][:]

    return a_all, u_all