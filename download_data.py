

import torchvision
import torchvision.transforms as transforms
def download_data():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)) # Normalizado que se le hace al mnist
    ])


    train_dataset = torchvision.datasets.MNIST(
        root='./data',
        train=True,
        download=False, # No lo descargo porque ya lo tengo xdxd
        transform=transform
    )


    test_dataset = torchvision.datasets.MNIST(
        root='./data',
        train=False,
        download=False,
        transform=transform
    )
    return train_dataset, test_dataset