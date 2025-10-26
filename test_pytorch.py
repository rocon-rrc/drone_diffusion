import torch

def run_pytorch_test():
    """
    Tests the PyTorch installation and CUDA availability.
    """
    print("--- PyTorch Installation Test ---")
    
    # 1. Check PyTorch version
    print(f"PyTorch version: {torch.__version__}")
    
    # 2. Check if CUDA is available
    is_available = torch.cuda.is_available()
    print(f"CUDA available: {is_available}")
    
    if not is_available:
        print("\nWarning: PyTorch was installed, but it cannot find a CUDA-enabled GPU.")
        print("The conversion will still work, but training and inference will be very slow on the CPU.")
        print("---------------------------------")
        return

    # 3. Get GPU information
    device_count = torch.cuda.device_count()
    current_device_idx = torch.cuda.current_device()
    device_name = torch.cuda.get_device_name(current_device_idx)
    
    print(f"Number of GPUs found: {device_count}")
    print(f"Current GPU Index: {current_device_idx}")
    print(f"Current GPU Name: {device_name}")

    # 4. Perform a test operation on the GPU
    try:
        print("\nPerforming a test tensor operation on the GPU...")
        # Create two tensors on the CPU
        x_cpu = torch.tensor([1.0, 2.0, 3.0])
        y_cpu = torch.tensor([4.0, 5.0, 6.0])
        
        # Move tensors to the GPU
        device = torch.device("cuda")
        x_gpu = x_cpu.to(device)
        y_gpu = y_cpu.to(device)
        
        # Perform addition on the GPU
        z_gpu = x_gpu + y_gpu
        
        # Move the result back to the CPU for printing
        z_cpu = z_gpu.to("cpu")
        
        print(f"Input Tensor 1 (on GPU): {x_gpu}")
        print(f"Input Tensor 2 (on GPU): {y_gpu}")
        print(f"Result of addition (on GPU): {z_gpu}")
        print(f"Result moved back to CPU: {z_cpu}")
        
        print("\nTest operation successful!")

    except Exception as e:
        print(f"\nAn error occurred during the GPU test operation: {e}")

    print("---------------------------------")


if __name__ == "__main__":
    run_pytorch_test()