if __name__ == '__main__':
    from src.dataset import get_dataloaders
    from src.model import build_model
    from src.train import train
    from src.evaluate import evaluate
    import torch

    DATA_DIR = 'data/cell_images'
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    dataloaders, class_names = get_dataloaders(DATA_DIR, batch_size=32)
    model = build_model(num_classes=2, freeze_backbone=True)
    model = train(model, dataloaders, epochs=20, device=DEVICE)

    model.load_state_dict(torch.load('best_model.pth'))
    evaluate(model, dataloaders['test'], class_names, device=DEVICE)