import torch

# Check if CUDA is available
if torch.cuda.is_available():
    print("CUDA is available. PyTorch can see the GPU.")
    print(f"Number of available GPUs: {torch.cuda.device_count()}")
    print(f"Current GPU device name: {torch.cuda.get_device_name(torch.cuda.current_device())}")
    
    # Optional: Verify a tensor can be moved to the GPU and an operation performed
    try:
        tensor_on_gpu = torch.rand(3, 3).cuda()
        print(f"Tensor successfully created on GPU:\n{tensor_on_gpu}")
        result_on_gpu = tensor_on_gpu * 2
        print(f"Operation performed on GPU:\n{result_on_gpu}")
    except RuntimeError as e:
        print(f"Error performing operation on GPU: {e}")
else:
    print("CUDA is not available. PyTorch cannot see the GPU.")
    print("Ensure you have a compatible NVIDIA GPU and the correct drivers and CUDA toolkit installed.")