from torch.utils.tensorboard import SummaryWriter
from PIL import  Image
import numpy as np

writer = SummaryWriter("logs")
image_path = "dataset/hymenoptera_data/train/ants/5650366_e22b7e1065.jpg"
image_PIL = Image.open(image_path)
image_array= np.array(image_PIL)

print(type(image_array))
print(image_array.shape)

writer.add_image("tarin", image_array, global_step=1, dataformats="HWC")
writer.close()
# # Y = X
# for i in range(100):
#     writer.add_scalar("Y = 2X", 2*i , i)
#
# writer.close()