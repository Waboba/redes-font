from download_data import download_data
import torch
import juez

def main():
   train,test=download_data()
   model = torch.load("modelos/juez.pth")
   juez.evaluar(model,test)


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    main()

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
