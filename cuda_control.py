import torch

# PyTorch sürümünü gösterir
print("PyTorch versiyon:", torch.__version__)

# CUDA'nın PyTorch tarafından görülüp görülmediğini kontrol eder
print("CUDA mevcut:", torch.cuda.is_available())

# Eğer CUDA mevcutsa, daha detaylı cihaz bilgilerini gösterir
if torch.cuda.is_available():
    print("GPU adı:", torch.cuda.get_device_name(0))
    print("CUDA versiyonu:", torch.version.cuda)