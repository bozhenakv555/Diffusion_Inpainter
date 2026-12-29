import os
import torch
from torchvision.utils import save_image

from model.dataset import InpaintingDataset
from model.unet import UNet
from model.diffusion_alg import DiffusionAlg


@torch.no_grad() #vypne pocitanenie gradientov (pri testovani neupravujeme vahy, setri to VRAM a zrychli beh)
def remove_noise(model, diffusion, x_masked, mask, timesteps_num, device): #spatna difuzia - opak doprednej(add_noise) -> generuje inpainting, domaluje nieco do obrazku s maskou
    b, _, h, w = x_masked.shape #vytiahneme rozmery obrazka: B, 3(pocet kanalov: nepotrbujeme), 128, 128

    #zacneme s cistym nahodnym sumom x_T (Gaussian noise ~ N(0, 1))
    x_t = torch.randn_like(x_masked, device=device)

    #ideme odzadu: od T-1 (999) az po 0
    for step in reversed(range(timesteps_num)):
        t = torch.full((b,), step, device=device, dtype=torch.long) #vytvori 1D tenzor dlzky B (1 cislo pre kazdy obrazok v batchi) naplneny aktualnym casovym krokom step, ako 64-bitovy int (long) na GPU/CPU kvoli indexovaniu

        t_norm = (t.float() / timesteps_num).view(b, 1, 1, 1) #premenime t na float, vydelime T aby bolo v rozsahu [0, 1] (normalizacia pre siet) a zmenime tvar z 1D [B] (1 cislo t pre kazdy obrazok v batchi) na 4D [B, 1, 1, 1] aby sa dalo na dalsom riadku roztiahnut na 128x128
        t_channel = t_norm.expand(b, 1, h, w) #roztiahneme na plochu 128x128 -> U-Net nevie prijat jedno samostatne cislo t, potrebuje rovnaky 2D format ako obrazok -> vytvorime "falosny" 1-kanalovy obrazok (h*w), kde ma kazdy pixel rovnaku hodnotu t_norm [0, 1], aby sa dal zlepit ako dalsi kanal

        #zlepime 8 vstupnych kanalov: 3(x_t) + 3(x_masked) + 1(mask) + 1(t_channel)
        model_input = torch.cat([x_t, x_masked, mask, t_channel], dim=1)

        #siet predpovie sum, ktory je momentalne v x_t
        predicted_noise = model(model_input)

        #vytiahneme koeficienty z DiffusionAlg pre aktualny krok t (fancy indexing + zmena tvaru na [B, 1, 1, 1] kvoli nasobeniu s obrazkom)
        beta_t = diffusion.betas[t].view(b, 1, 1, 1) #sila sumu v kroku t
        noise_weight_t = diffusion.noise_weights[t].view(b, 1, 1, 1) #sqrt(1 - alpha_bar_t)
        inv_sqrt_alpha_t = (1.0 / torch.sqrt(diffusion.alphas[t])).view(b, 1, 1, 1) #prevratena hodnota (1 / sqrt(alpha_t)) -> vrati obrazku povodnu silu signalu po odcitani sumu

        #DDPM vzorec na 1 krok odsumenia (t -> t-1):
        #1) (beta_t / noise_weight_t) * predicted_noise -> z celkoveho predpovedaneho sumu vyberie len malu cast pre tento 1 krok
        #2) x_t - (...) -> odcita tuto cast sumu z aktualneho obrazka
        #3) inv_sqrt_alpha_t * (...) -> vynasobi 1/sqrt(alpha_t), aby sa obrazku vratila povodna mierka signalu z kroku t-1
        x_t = inv_sqrt_alpha_t * (x_t - (beta_t / noise_weight_t) * predicted_noise)

        #ak nie sme v poslednom kroku cyklu (t > 0), pridame malu cast nahodneho sumu aby vysledok nebol rozmazany
        if step > 0:
            noise = torch.randn_like(x_t)
            sigma_t = torch.sqrt(beta_t)
            x_t = x_t + sigma_t * noise

    #vystup orezeme do bezpecneho rozsahu [-1, 1] (predpoklad normalizacie z datasetu)
    x_t = torch.clamp(x_t, -1.0, 1.0)
    return x_t


def test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Testing on:", device)

    dataset_path = "D:/diffusion_inpainting/data/trainPlaces365"
    weights_path = "36k_test_unet_weights.pth"
    patch_size = 128
    timesteps_num = 1000

    #nacitame dataset a zoberieme si ukazkovy obrazok
    dataset = InpaintingDataset(image_dir=dataset_path, patch_size=patch_size)
    idx = 999 #index obrazka v datasete 
    x_0, mask, x_masked = dataset[idx]

    #dataset[0] vracia 3D tenzor [C, H, W], ale model caka 4D [B, C, H, W] -> unsqueeze(0) prida rozmer batchu (B=1, lebo testujeme pre 1 obr) na index 0 a .to(device) to presunie na GPU/CPU
    x_0 = x_0.unsqueeze(0).to(device) #[3, 128, 128] -> [1, 3, 128, 128]
    mask = mask.unsqueeze(0).to(device) #[1, 128, 128] -> [1, 1, 128, 128]
    x_masked = x_masked.unsqueeze(0).to(device) #[3, 128, 128] -> [1, 3, 128, 128]

    #vytvorime model a nacitame natrenovane vahy
    model = UNet(in_ch=8, out_ch=3).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device)) #zdedena PyTorch funkcia: torch.load otvori subor s vahami na spravnom device (GPU/CPU) a load_state_dict ich naleje do prazdneho UNetu
    model.eval() #zdedena PyTorch funkcia: prepne siet z treningoveho rezimu do testovacieho (vypne dropout/upravuje batchnorm, aby bol vystup stabilny)

    diffusion = DiffusionAlg(timesteps_num=timesteps_num, comp_device=device)

    print("Generating inpainting...")
    result = remove_noise(model, diffusion, x_masked, mask, timesteps_num, device)

    #prevedieme obrazky z rozsahu [-1, 1] spat do [0, 1] aby sa dali ulozit ako normalny obrazok
    def denorm(tensor):
        return (tensor + 1.0) / 2.0

    os.makedirs("results", exist_ok=True)
    #zlepime vedla seba: [original | zamaskovany | vygenerovany]
    comparison = torch.cat([denorm(x_0), denorm(x_masked), denorm(result)], dim=3)
    save_image(comparison, f"results/inpainting_test{idx}.png")
    print(f"Saved comparison to results/inpainting_test{idx}.png")


if __name__ == "__main__":
    test()