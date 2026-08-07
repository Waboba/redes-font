import torch
from model import UNet
import torchvision.utils as vutils
@torch.no_grad()
def sample(model, condition, *, n_steps, w, device, **kwargs):

    model.eval()

    y = condition['y']
    token_nulo = condition['nada']

    if 'X0' in condition:
        x = condition['X0']
    else:
        x = torch.randn(y.size(0), 1, 28, 28, device=device)

    h = 1.0 / n_steps

    for i in range(n_steps):
        t = torch.full((x.size(0),), i * h, device=device)

        u_incond = model(x, t, token_nulo)
        u_cond = model(x, t, y)

        u_cfg = (1 - w) * u_incond + w * u_cond
        x = x + h * u_cfg

    return x


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    num_classes = 10
    y_test =torch.full((num_classes,),5, dtype=torch.long, device=device) #generamos diez 5s
    token_nulo_test = torch.full((num_classes,), num_classes, dtype=torch.long, device=device)
    x0_test = torch.randn(num_classes, 1, 32, 32, device=device) # para que me coincida el tamñao de la red

    condition = {'y': y_test, 'nada': token_nulo_test, 'X0': x0_test}

    model=UNet(clases=num_classes).to(device)
    model.load_state_dict(torch.load("modelos/modelo_cfg.pt"))
    imagenes=sample(model, condition, n_steps=100, w=2.0, device=device)
    vutils.save_image(imagenes, "grilla_mnist_cfg.png", nrow=5, normalize=True)