from PIL import Image
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

writer = SummaryWriter("logs")
img = Image.open("images/Patrick.png")
print(img)

#ToTensor
tensor_img = transforms.ToTensor()(img)
writer.add_image("Tensor_img", tensor_img)

# Normalize
print(tensor_img[0][0][0])
img_norm = transforms.Normalize([1, 3, 5], [3, 2, 1])(tensor_img)
print(img_norm[0][0][0])
writer.add_image("img_norm", img_norm, 1)

# Resize
print(img)
trans_resize = transforms.Resize((512, 512))
img_resize = trans_resize(img)
img_resize = transforms.ToTensor()(img_resize)
writer.add_image("img_resize", img_resize, 0)
print(img_resize)


writer.close()
