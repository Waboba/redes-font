

import torchvision
import torchvision.transforms as transforms

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)) # Normalizado que se le hace al mnist
])


train_dataset = torchvision.datasets.MNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

# 3. Download and load the test data
test_dataset = torchvision.datasets.MNIST(
    root='./data',
    train=False,        # Load testing data
    download=True,
    transform=transform
)