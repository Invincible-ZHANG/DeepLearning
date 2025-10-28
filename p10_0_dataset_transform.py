

from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms, datasets

dataset_transform = transforms.Compose([
    transforms.ToTensor()
])

train_set = datasets.CIFAR10(root='./dataset', train=True, transform=dataset_transform, download=True)
test_set = datasets.CIFAR10(root='./dataset', train=False, transform=dataset_transform, download=True)

writer = SummaryWriter("p10")
for i in range(10):
    img, label = train_set[i]
    writer.add_image("TEST_SET", img, i)
    # writer.add_image("label", label, i)

writer.close()