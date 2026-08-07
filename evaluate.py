import torch
from model_clf import CNN
from model import UNet
from sample import sample
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import torch.nn.functional as F

def obtener_metricas(ruta_difusion, ruta_clasificador, w, batch_size=100, n_steps=50):
    device = torch.device("cuda")

    modelo_difusion = UNet(in_channels=1, out_channels=1, base_channels=32, clases=10).to(device)
    modelo_difusion.load_state_dict(torch.load(ruta_difusion))
    modelo_difusion.eval()

    modelo_clasificador = CNN().to(device)
    modelo_clasificador.load_state_dict(torch.load(ruta_clasificador))
    modelo_clasificador.eval()

    num_classes = 10
    fidelidad = []
    diversidad = []
    token_nulo = torch.full((batch_size,),num_classes, dtype=torch.long, device=device)

    with torch.no_grad():
        for c in range(num_classes):
            y_cond = torch.full((batch_size,), c, dtype=torch.long, device=device)
            x0 = torch.randn(batch_size, 1, 32, 32, device=device)

            condition = {'y': y_cond, 'nada': token_nulo, 'X0': x0}
            x_gen = sample(modelo_difusion, condition, n_steps=n_steps, w=w, device=device)

            x_gen_clf = F.interpolate(x_gen, size=(28, 28), mode='bilinear', align_corners=False)

            preds = modelo_clasificador(x_gen_clf)
            pred_classes = torch.argmax(preds, dim=1)
            fidelidad_clase = (pred_classes == c).sum().item() / batch_size
            fidelidad.append(fidelidad_clase)

            x_flat = x_gen.view(batch_size, -1)
            distancias = torch.cdist(x_flat, x_flat, p=2.0)
            diversidad.append(distancias.sum().item() / (batch_size * (batch_size - 1)))

    return fidelidad, diversidad


if __name__ == "__main__":
    ruta_clf = "modelos/clasificador.pth"

    fid_cond, div_cond = obtener_metricas("modelos/modelo_cond.pt", ruta_clf, w=1.0)
    fid_cfg, div_cfg = obtener_metricas("modelos/modelo_cfg.pt", ruta_clf, w=2.0)

    matriz_fid = np.array([fid_cond, fid_cfg])
    matriz_div = np.array([div_cond, div_cfg])

    fig, axes = plt.subplots(2, 1, figsize=(10, 6))

    sns.heatmap(matriz_fid, annot=True, fmt=".2f", cmap="YlGnBu", ax=axes[0], yticklabels=["Cond (w=1)", "CFG (w=2)"],
                xticklabels=range(10))
    axes[0].set_title("Fidelidad Condicional por Clase")

    sns.heatmap(matriz_div, annot=True, fmt=".2f", cmap="YlOrRd", ax=axes[1], yticklabels=["Cond (w=1)", "CFG (w=2)"],
                xticklabels=range(10))
    axes[1].set_title("Diversidad por Clase")

    plt.tight_layout()
    plt.savefig("comparacion_heatmaps.png")
    plt.show()