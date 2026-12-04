import time
import copy
import torch
from torch.utils.data import TensorDataset, DataLoader

def erro_relativo_l2(u_pred, u_ref):
    # Calcula ||u_pred - u_ref||_2 / ||u_ref||_2 por amostra e tira a média do lote
    diff_norm = (u_pred - u_ref).reshape(len(u_pred), -1).norm(dim=1)
    ref_norm = u_ref.reshape(len(u_ref), -1).norm(dim=1)
    return (diff_norm / ref_norm).mean()

def perda_relativa_l2_quadrada(u_pred, u_ref):
    # Perda padrão do artigo original da FNO (média de e^2 no lote)
    diff_sq = ((u_pred - u_ref).reshape(len(u_pred), -1) ** 2).sum(dim=1)
    ref_sq = (u_ref.reshape(len(u_ref), -1) ** 2).sum(dim=1)
    return (diff_sq / ref_sq).mean()

def train(modelo, x_treino, y_treino, x_validacao, y_validacao, epocas=100, batch_size=32, lr=1e-3, weight_decay=1e-4, semente=0, dispositivo="cuda", verbose=True):
    torch.manual_seed(semente)
    modelo = modelo.to(dispositivo)

    loader_treino = DataLoader(
        TensorDataset(
            torch.as_tensor(x_treino, dtype=torch.float32),
            torch.as_tensor(y_treino, dtype=torch.float32)
        ),
        batch_size=batch_size,
        shuffle=True
    )

    loader_validacao = DataLoader(
        TensorDataset(
            torch.as_tensor(x_validacao, dtype=torch.float32),
            torch.as_tensor(y_validacao, dtype=torch.float32)
        ),
        batch_size=batch_size,
        shuffle=False
    )

    otimizador = torch.optim.AdamW(
        modelo.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        otimizador,
        T_max=epocas,
        eta_min=1e-6
    )

    historico = {
        "perda_treino": [],
        "perda_validacao": [],
        "erro_rel_treino": [],
        "erro_rel_validacao": [],
        "lr": []
    }

    melhor_perda = float("inf")
    melhor_estado = None
    melhor_epoca = 0

    inicio = time.perf_counter()

    for epoca in range(1, epocas + 1):
        modelo.train()
        perda_ep, erro_ep, n_amostras = 0.0, 0.0, 0

        for xb, yb in loader_treino:
            xb, yb = xb.to(dispositivo), yb.to(dispositivo)

            otimizador.zero_grad()
            pred = modelo(xb)

            perda = perda_relativa_l2_quadrada(pred, yb)
            perda.backward()
            otimizador.step()

            bs = len(xb)
            perda_ep += perda.item() * bs
            erro_ep += erro_relativo_l2(pred.detach(), yb).item() * bs
            n_amostras += bs

        scheduler.step()

        modelo.eval()
        perda_val, erro_val, n_val = 0.0, 0.0, 0

        with torch.no_grad():
            for xb, yb in loader_validacao:
                xb, yb = xb.to(dispositivo), yb.to(dispositivo)

                pred = modelo(xb)

                bs = len(xb)
                perda_val += perda_relativa_l2_quadrada(pred, yb).item() * bs
                erro_val += erro_relativo_l2(pred, yb).item() * bs
                n_val += bs

        perda_treino = perda_ep / n_amostras
        erro_treino = erro_ep / n_amostras
        perda_validacao = perda_val / n_val
        erro_validacao = erro_val / n_val

        historico["perda_treino"].append(perda_treino)
        historico["perda_validacao"].append(perda_validacao)
        historico["erro_rel_treino"].append(erro_treino)
        historico["erro_rel_validacao"].append(erro_validacao)
        historico["lr"].append(otimizador.param_groups[0]["lr"])

        if perda_validacao < melhor_perda:
            melhor_perda = perda_validacao
            melhor_estado = copy.deepcopy(modelo.state_dict())
            melhor_epoca = epoca

        if verbose and (epoca % max(1, epocas // 10) == 0 or epoca == 1):
            print(
                f"Época {epoca:03d}/{epocas:03d} | "
                f"Perda Treino: {perda_treino:.2e} | "
                f"Perda Validação: {perda_validacao:.2e} | "
                f"Erro Rel. Validação: {erro_validacao:.2%}"
            )

    duracao = time.perf_counter() - inicio

    modelo.load_state_dict(melhor_estado)
    modelo.eval()

    preds = []

    with torch.no_grad():
        for xb, _ in loader_validacao:
            preds.append(modelo(xb.to(dispositivo)).cpu())

    u_pred_validacao = torch.cat(preds, dim=0)

    if verbose:
        print(
            f"\nTreinamento concluído em {duracao:.1f}s | "
            f"Melhor época: {melhor_epoca} | "
            f"Melhor perda de validação: {melhor_perda:.2e}"
        )

    return {
        "modelo": modelo,
        "historico": historico,
        "duracao": duracao,
        "u_pred": u_pred_validacao,
        "melhor_epoca": melhor_epoca,
        "melhor_perda": melhor_perda,
        "n_params": sum(p.numel() for p in modelo.parameters())
    }