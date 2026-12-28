import torch
class DiffusionAlg:
    #default parameters from DDPM (ho et al., 2020, section 4)
    def __init__(self, timesteps_num: int = 1000, beta_start: float = 0.0001, beta_end: float = 0.02, comp_device: str = "cpu"): 
        self.timestep_num = timesteps_num #T
        self.comp_device = comp_device
        self.betas = torch.linspace(beta_start, beta_end, timesteps_num, device=comp_device) #1D tensor - betas (variance schedule: added noise intensity) for t from 0 to T-1
        self.alphas = 1.0 - self.betas
        self.alphas_cumulative = torch.cumprod(self.alphas, dim=0) #cumulative signal keeping factor: alpha_bar_t = celkovy sucin self.alphas (1D tensor (shape: [T])); dim=0 targets its first and only axis (0-indexed), as dim=1 doesn't exist
        
        #precompute signal (clean image) and noise weights for forward diffusion
        self.signal_weights = torch.sqrt(self.alphas_cumulative) #defines what percent of the initial pic x0 is left in time step t, at the start(0) is ~1, at the end(T-1) is ~0
        self.noise_weights = torch.sqrt(1.0 - self.alphas_cumulative) #--||-- of noise is left (0: ~0, T-1: ~1)

    #forward diffusion process q(x_t | x_0): from clean image x_0 to noisy x_t (ho et al., 2020, eq. 4)
    def add_noise(self, clean_images: torch.Tensor, timesteps4batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = clean_images.shape[0] #B from 4D tensor [B, C, H, W] - number of images processed simultaneously in one forward pass: 
        #B-batch_size(size of the ds part model is currently processing, C-channel(mostly 3=RGB), H-image height(pixel count vertically), W-img width
       
        noise = torch.randn_like(clean_images) #sample gaussian noise epsilon ~ N(0, I) matching x_0(clean_images) shape and device

        #get signal sqrt(alpha_bar_t) and noise sqrt(1 - alpha_bar_t) scales reshaped to [B, 1, 1, 1]
        signal_scale = self.signal_weights[timesteps4batch].reshape(batch_size, 1, 1, 1) #convert 1D [B] to 4D tensor [B, 1, 1, 1] ready to multiply with [B, C, H, W]
        noise_scale = self.noise_weights[timesteps4batch].reshape(batch_size, 1, 1, 1) #tensor1[tensor2] - fancy indexing: we're picking weights only for specific timesteps for specific imgs of the current batch

        #forward step: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon
        noisy_images = signal_scale * clean_images + noise_scale * noise
        return noisy_images, noise #return both x_t (noisy_images: for u-net input) and epsilon (added gaussian noise: for mse loss)

#for testing: "if" runs this test block only when executing this file directly and skips it when DiffusionAlg is imported into another file
if __name__ == "__main__": 
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running forward diffusion test on: {device}")

    diff = DiffusionAlg(timesteps_num=1000, comp_device=device)

    #dummy batch of 4 white images (all pixel values = 1.0, so initial mean = 1.0, variance = 0.0)
    dummy_images = torch.ones(4, 3, 128, 128, device=device)
    test_timesteps = torch.tensor([0, 250, 500, 999], device=device)

    noisy_batch, added_noise = diff.add_noise(dummy_images, test_timesteps)

    for i in range(4):
        t_val = test_timesteps[i].item()
        mean_val = noisy_batch[i].mean().item()
        var_val = noisy_batch[i].var().item()
        print(f"Step t={t_val:3d} | mean: {mean_val:.4f} (expected -> 0) | variance: {var_val:.4f} (expected -> 1)")