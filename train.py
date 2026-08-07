import torch
import numpy as np
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from model import UNet

def train(model, data, *, n_epochs, lr, device, seed, label_dropout=0.0, **kwargs):
    torch.manual_seed(seed)
    np.random.seed(seed)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {'loss': []}

    token_nulo = kwargs.get('nada', 10)

    model.train()

    for epoch in range(n_epochs):
        running_loss = 0.0
        n_seen = 0

        # 'data' debe ser un DataLoader que retorne (imagenes, etiquetas)
        for z, y in data:
            z = z.to(device)
            y = y.to(device)

            b_size = z.size(0) # Si entrenamos, con qué proporción lo hacemos no condicionadoo
            if label_dropout > 0.0:
                drop_mask = torch.rand(b_size, device=device) < label_dropout
                y[drop_mask] = token_nulo

            # Generar ruido inicial epsilon
            eps = torch.randn_like(z)

            # Muestrear t uniformemente en [0, 1), hacer todos es una banda
            t = torch.rand((b_size,), device=device)
            # Reshape para que coincida con las dimensiones de la imagen en el broadcasting
            t_view = t.view(b_size, 1, 1, 1)
            x_t = (1 - t_view) * eps + t_view * z

            # El objetivo a predecir
            target = z - eps

            # Predicción de la red
            pred = model(x_t, t, y)
            loss = ((pred - target) ** 2).mean()

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * b_size
            n_seen += b_size

        avg_loss = running_loss / n_seen
        history['loss'].append(avg_loss)
        print(f"Epoch {epoch + 1:3d}/{n_epochs} - loss: {avg_loss:.4f}")

    return history


if __name__ == "__main__":


    transform = transforms.Compose([
        transforms.Resize(32), # Para que no me alegue la arquitectura de la UNet
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # Normalizado que se le hace al mnist
    ])

    train_dataset = torchvision.datasets.MNIST(
        root='./data',
        train=True,
        download=False,
        transform=transform
    )
    epochs = 10
    batch_size = 128
    lr = 1e-3
    seed = 0
    label_dropout = 0
    out = "modelo_cond"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = DataLoader(train_dataset, batch_size=batch_size)

    model = UNet(in_channels=1, out_channels=1, base_channels=32, clases=10).to(device)
    historial = train(
        model,
        train_loader,
        n_epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        device=device,
        seed=seed,
        label_dropout=label_dropout,
        token_nulo=10
    )

    out_pt = f"{out}.pt"
    torch.save(model.state_dict(), "./modelos/"+out_pt)

    out_png = f"{out}_loss.png"
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, epochs + 1), historial['loss'], marker='o', linestyle='-')
    plt.xlabel("Épocas")
    plt.ylabel("Pérdida (MSE)")
    plt.title(f"Curva de Pérdida promedio - Con Dropout: {label_dropout}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("./modelos/"+out_png)
    plt.close()