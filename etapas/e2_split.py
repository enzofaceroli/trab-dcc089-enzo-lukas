import h5py
import numpy as np

def create_and_save_split(h5_path="darcy_flow_2d_32x32.h5", seed=42, train_ratio=0.70, val_ratio=0.15):
    """
    Exigência 2.1 e 2.3: Realiza a divisão treino/validação/teste por sorteio uniforme
    e salva os índices e metadados no grupo 'split' do HDF5.
    """
    rng = np.random.default_rng(seed)

    with h5py.File(h5_path, "r") as f:
        n_total = f["a"].shape[0]

    perm = rng.permutation(n_total)

    n_train = int(train_ratio * n_total)
    n_val = int(val_ratio * n_total)

    train_idx = np.sort(perm[:n_train])
    val_idx = np.sort(perm[n_train:n_train + n_val])
    test_idx = np.sort(perm[n_train + n_val:])

    with h5py.File(h5_path, "a") as f:
        if "split" in f:
            del f["split"]

        split_grp = f.create_group("split")
        split_grp.attrs["estrategia"] = (
            "Sorteio aleatorio uniforme (cada campo de permeabilidade a(x,y) "
            "foi gerado de forma independente, sem dependencia temporal ou por blocos)."
        )
        split_grp.attrs["proporcao"] = f"{int(train_ratio*100)}/{int(val_ratio*100)}/{int(round((1-train_ratio-val_ratio)*100))}"
        split_grp.attrs["seed"] = int(seed)
        split_grp.attrs["tamanho_treino"] = len(train_idx)
        split_grp.attrs["tamanho_validacao"] = len(val_idx)
        split_grp.attrs["tamanho_teste"] = len(test_idx)

        split_grp.create_dataset("train_idx", data=train_idx)
        split_grp.create_dataset("val_idx", data=val_idx)
        split_grp.create_dataset("test_idx", data=test_idx)

def verify_no_leakage(h5_path="darcy_flow_2d_32x32.h5"):
    """
    Exigência 2.4: Verifica em código que nenhuma amostra aparece em dois conjuntos
    e que a soma dos conjuntos corresponde ao total de amostras.
    """
    with h5py.File(h5_path, "r") as f:
        n_total = f["a"].shape[0]
        train_idx = f["split/train_idx"][:]
        val_idx = f["split/val_idx"][:]
        test_idx = f["split/test_idx"][:]

    assert len(set(train_idx) & set(val_idx)) == 0, "Vazamento detectado entre treino e validação!"
    assert len(set(train_idx) & set(test_idx)) == 0, "Vazamento detectado entre treino e teste!"
    assert len(set(val_idx) & set(test_idx)) == 0, "Vazamento detectado entre validação e teste!"
    assert len(train_idx) + len(val_idx) + len(test_idx) == n_total, "Total de índices difere do dataset!"

    print("Verificação de vazamento OK: conjuntos totalmente disjuntos.")

def split_summary(h5_path="darcy_flow_2d_32x32.h5"):
    """
    Exigência 2.1 e 2.2: Exibe a estratégia escolhida, o motivo, a semente e os tamanhos.
    """
    with h5py.File(h5_path, "r") as f:
        split_grp = f["split"]
        seed = split_grp.attrs["seed"]
        estrategia = split_grp.attrs["estrategia"]
        proporcao = split_grp.attrs["proporcao"]
        n_train = len(split_grp["train_idx"])
        n_val = len(split_grp["val_idx"])
        n_test = len(split_grp["test_idx"])

    print("\n=== RESUMO DA DIVISÃO (ETAPA 2) ===")
    print(f"Estratégia: {estrategia}")
    print(f"Proporção: {proporcao} | Semente (seed): {seed}")
    print(f"Tamanhos -> Treino: {n_train} | Validação: {n_val} | Teste: {n_test}")

def get_splits(h5_path="darcy_flow_2d_32x32.h5"):
    """
    Função utilitária para carregar os conjuntos a e u já separados em treino, validação e teste.
    """
    with h5py.File(h5_path, "r") as f:
        train_idx = f["split/train_idx"][:]
        val_idx = f["split/val_idx"][:]
        test_idx = f["split/test_idx"][:]

        a_all = f["a"][:]
        u_all = f["u"][:]

    return {
        "a_train": a_all[train_idx],
        "u_train": u_all[train_idx],
        "a_val": a_all[val_idx],
        "u_val": u_all[val_idx],
        "a_test": a_all[test_idx],
        "u_test": u_all[test_idx],
    }