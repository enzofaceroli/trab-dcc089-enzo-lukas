import numpy as np
import matplotlib.pyplot as plt


def plot_training_curves(historico, title_prefix="FNO2d", save_path="etapa6_curvas_treino.png"):
    epocas = range(1, len(historico["perda_treino"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(epocas, historico["perda_treino"], label="Treino")
    axes[0].plot(epocas, historico["perda_validacao"], label="Validação")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Perda Relativa L2²")
    axes[0].set_title(f"{title_prefix} — Curva de Perda")
    axes[0].grid(True, which="both", linestyle=":", alpha=0.5)
    axes[0].legend()

    axes[1].plot(epocas, historico["erro_rel_treino"], label="Treino")
    axes[1].plot(epocas, historico["erro_rel_validacao"], label="Validação")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Erro Relativo L2 Médio")
    axes[1].set_title(f"{title_prefix} — Erro Relativo L2")
    axes[1].grid(True, which="both", linestyle=":", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()


def plot_test_error_cases(u_test, u_pred, epsilon_k, save_path="etapa6_casos_teste.png"):
    """
    Plota alvo, previsão e erro absoluto para 3 amostras do teste:
    menor erro, erro mediano e maior erro.
    """
    ordem = np.argsort(epsilon_k)
    idx_min = ordem[0]
    idx_med = ordem[len(ordem) // 2]
    idx_max = ordem[-1]

    casos = [
        ("Menor Erro", idx_min),
        ("Erro Mediano", idx_med),
        ("Maior Erro", idx_max),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(11, 10))

    for row, (label, idx) in enumerate(casos):
        alvo = u_test[idx, 0]
        prev = u_pred[idx, 0]
        erro_abs = np.abs(alvo - prev)

        vmin, vmax = alvo.min(), alvo.max()

        im0 = axes[row, 0].imshow(alvo, cmap="magma", origin="lower", extent=[0, 1, 0, 1], vmin=vmin, vmax=vmax)
        axes[row, 0].set_title(f"{label} (idx={idx}) — Alvo u")
        plt.colorbar(im0, ax=axes[row, 0], fraction=0.046, pad=0.04)

        im1 = axes[row, 1].imshow(prev, cmap="magma", origin="lower", extent=[0, 1, 0, 1], vmin=vmin, vmax=vmax)
        axes[row, 1].set_title(f"Previsão û (ε={epsilon_k[idx]:.2%})")
        plt.colorbar(im1, ax=axes[row, 1], fraction=0.046, pad=0.04)

        im2 = axes[row, 2].imshow(erro_abs, cmap="inferno", origin="lower", extent=[0, 1, 0, 1])
        axes[row, 2].set_title("Erro Absoluto |u - û|")
        plt.colorbar(im2, ax=axes[row, 2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()


def plot_error_histogram(epsilon_fno, epsilon_mlp=None, save_path="etapa6_histograma_erro.png"):
    """
    Histograma do erro relativo L2 por amostra no teste.
    """
    plt.figure(figsize=(8, 4))
    plt.hist(epsilon_fno * 100, bins=20, alpha=0.75, label="FNO2d", edgecolor="black")

    if epsilon_mlp is not None:
        plt.hist(epsilon_mlp * 100, bins=20, alpha=0.55, label="Baseline MLP", edgecolor="black")

    plt.xlabel("Erro Relativo L2 (%)")
    plt.ylabel("Número de Amostras")
    plt.title("Distribuição do Erro Relativo L2 no Conjunto de Teste")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()