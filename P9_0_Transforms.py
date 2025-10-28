from PIL import Image
from torch.utils.tensorboard import SummaryWriter

from torchvision import transforms

image_path = "dataset/data/train/ants_image/0013035.jpg"
img = Image.open(image_path)

writer = SummaryWriter("logs")

tensor_img = transforms.ToTensor()(img)

writer.add_image("Tensor_img", tensor_img)
writer.close()
# print(tensor_img)
