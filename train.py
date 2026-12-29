import os #na vytvorenie priecinka pre checkpoints
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model.dataset import InpaintingDataset
from model.unet import UNet
from model.diffusion_alg import DiffusionAlg 

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") #pouzi gpu ak je dostupne, inak cpu
    print("Training on:", device)

    dataset_path = "D:/diffusion_inpainting/data/trainPlaces365"
    patch_size = 128
    batch_size = 8
    epochs = 40
    timesteps_num = 1000 #T

    dataset = InpaintingDataset(image_dir=dataset_path, patch_size=patch_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True) #DataLoader zabali dataset, zamiesa ho (shuffle=True) a vracia batches, num_workers=2 a pin_memory=True zrychlia nacitavanie obrazkov z disku

    model = UNet(in_ch=8, out_ch=3).to(device) #presunieme siet na gpu/cpu
    diffusion = DiffusionAlg(timesteps_num=timesteps_num, comp_device=device) 

    learning_rate = 0.0001 #velkost kroku upravy vah pocas ucenia  

    #loss_fun = nn.MSELoss() #MSELoss: meria priemerny stvorec ich rozdielu

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate) #optimizer (Adam) upravuje vahy siete na zaklade gradientov

    #GradScaler = ochrana pre FP16 vypocty (16-bit cisla su mensie a rychlejsie ako standartne 32-bit, ale velmi male gradienty by sa v nich zaokruhlili na 0 = underflow)
    #scaler bude pred backpropagation docasne zvacsovat loss (aby gradienty nezmizli) a pred upravou vah ich zase vrati na normalnu velkost
    scaler = torch.amp.GradScaler('cuda')
    
    os.makedirs("checkpoints_36k", exist_ok=True) #vytvori priecinok checkpoints ak este neexistuje (exist_ok=True aby nepadlo ak uz tam je)
    model.train() #prepne siet do trenovacieho rezimu
    for epoch in range(epochs):
        total_loss = 0.0
        for x_0, mask, x_masked in loader: #pre kazdy batch z loadera
            #presunieme batch na rovnake zariadenie ako model (gpu alebo cpu)
            x_0 = x_0.to(device) #[B, 3, 128, 128]
            mask = mask.to(device) #[B, 1, 128, 128]
            x_masked = x_masked.to(device) #[B, 3, 128, 128]

            b = x_0.shape[0] #=B=aktualna velkost davky (posledny batch moze byt mensi)

            t = torch.randint(0, timesteps_num, (b,), device=device) #nahodne vylosujeme t (cas krok) pre kazdy obrazok v batchi - iny od 0 po timesteps_num-1
            #->vyberie nahodnu silu sumu pre kazdy obrazok v batchi aby sa siet naucila odsumovat vsetky urovne naraz

            x_t, noise = diffusion.add_noise(x_0, t)

            t_norm = (t.float() / timesteps_num).view(b, 1, 1, 1) #premenime normalizovany z intervalu [0,T-1] na [0,1] 1D tenzor t (tvar(shape): [B] - zoznam t-ciek pre kazdy obrazok z batchu) na 4D: [B, 1, 1, 1]
            t_channel = t_norm.expand(b, 1, patch_size, patch_size) #pre kazdy obrazok v batchi roztiahne jeho normalizovane cislo t na celu plochu patch_size*patch_size aby sa dalo prilepit ako 8. kanal na vstup U-Netu (in_ch)

            model_input = torch.cat([x_t, x_masked, mask, t_channel], dim=1) #in_ch (dim=1 nechava rovnaky pocet jednotlivych kanalov a iba ich zlepi do jedneho zoznamu) = 8 = 3(x_t) + 3(x_masked) + 1(mask) + 1(t_channel)
        
            #siet predpovie aky sum bol pridany
            #predicted_noise = model(model_input)
            #spocitame chybu (loss) medzi predpovedou a skutocnym sumom
            #loss = loss_fun(predicted_noise, noise) #MSELoss: meria priemerny stvorec ich rozdielu

            #backpropagation: vynulovat stare gradienty -> vyratat nove -> upravit vahy
            optimizer.zero_grad() #vynulovat stare gradienty z predchadzajuceho batchu
            #loss.backward()

            #autocast('cuda') zapina Mixed Precision (miesanie FP16 a FP32):
            #->tazke operacie (konvolucie v U-Nete) pusti v rychlom a uspornom FP16 (setri VRAM na RTX 2050)
            #->citlive operacie (napr. pocitanie lossu) necha automaticky v presnom FP32, aby nevznikla numericka chyba
            with torch.amp.autocast('cuda'):
                predicted_noise = model(model_input) #siet predpovie sum (vacsinou v FP16)
                
                #weighted MSE loss: hlavna vaha (1.0) je na diere (mask), mala (0.05) na pozadi
                mse_per_pixel = (predicted_noise - noise) ** 2 #chyba pre kazdy pixel zvlast
                weight_map = mask * 1.0 + (1.0 - mask) * 0.05 #mapa vah: 1.0 kde je maska (diera), 0.05 kde je zname pozadie
                loss = (mse_per_pixel * weight_map).sum() / (weight_map.sum() * 3 + 1e-8) #vazeny priemer (krat 3 lebo RGB ma 3 kanaly, +1e-8 aby sme nedelili nulou ak by bola maska prazdna)

            #namiesto klasickeho loss.backward() a optimizer.step() pouzijeme scaler (3 kroky):
            scaler.scale(loss).backward() #1. docasne vynasobi loss velkym cislom a spocita gradienty -> aj male gradienty ostanu dost velke a nezmiznu do 0
            scaler.step(optimizer) #2. vydeli gradienty spat tym istym cislom (unscale) na realnu velkost a cez Adam upravi vahy siete (ak by tam bolo NaN/Inf, tento krok preskoci)
            scaler.update() #3. skontroluje, ci sa cisla nepretiekli (Inf/NaN) -> ak ano, zmensi nasobitel pre dalsi krok; ak nie, skusi ho postupne zvacsovat
            
            total_loss += loss.item() #item() vytiahne obycajne cislo z tenzora

        avg_loss = total_loss / len(loader)
        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {avg_loss:.4f}")

        #kazdych 4 epoch ulozime priebezne vahy (checkpoint) aby sme neprisli o progres ak trening spadne alebo ho prerusime
        if (epoch + 1) % 4 == 0: #+1 lebo epoch zacina od 0, % 4 == 0 znamena delitelne 4 bezo zvysku
            torch.save(model.state_dict(), f"checkpoints_36k/36k_unet_epoch_{epoch+1}.pth")
            print(f"Checkpoint saved: checkpoints_36k/36k_unet_epoch_{epoch+1}.pth")

    #ulozenie natrenovanych vah
    torch.save(model.state_dict(), "36k_test_unet_weights.pth")
    print("Model saved to 36k_test_unet_weights.pth")


if __name__ == "__main__":
    train()