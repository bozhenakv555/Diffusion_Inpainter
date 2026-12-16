import torch #pytorch

print(f"PyTorch version: {torch.__version__}")

# check if nvidia cuda drivers and gpu are accessible
cuda_available = torch.cuda.is_available()
print(f"CUDA available: {cuda_available}")

if cuda_available:
    # create a device object pointing to the nvidia gpu
    device = torch.device("cuda")
    
    # query gpu model name (index 0 means the first nvidia gpu)
    print(f"GPU device: {torch.cuda.get_device_name(0)}")
    
    # get total video memory in bytes and convert to gigabytes (1024^3)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"Available VRAM: {vram_gb:.2f} GB")

    # allocate two 1000x1000 matrices with standard normal noise directly in vram
    a = torch.randn(1000, 1000, device=device)
    b = torch.randn(1000, 1000, device=device)
    
    # perform parallel matrix multiplication on gpu tensor cores
    c = torch.matmul(a, b)
    
    # verify that the resulting tensor resides on the gpu
    print(f"Matrix multiplication successful. Result device: {c.device}")
else:
    print("Warning: GPU not detected, computations will run on CPU.")