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
    batch_size = 4
    epochs = 50
    timesteps_num = 1000 #T

    dataset = InpaintingDataset(image_dir=dataset_path, patch_size=patch_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True) #DataLoader zabali dataset, zamiesa ho (shuffle=True) a vracia batches

    model = UNet(in_ch=8, out_ch=3).to(device) #presunieme siet na gpu/cpu
    diffusion = DiffusionAlg(timesteps_num=timesteps_num, comp_device=device) 

    learning_rate = 0.0001 #velkost kroku upravy vah pocas ucenia  

    loss_fun = nn.MSELoss() #MSELoss: meria priemerny stvorec ich rozdielu

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate) #optimizer (Adam) upravuje vahy siete na zaklade gradientov

    os.makedirs("checkpoints", exist_ok=True) #vytvori priecinok checkpoints ak este neexistuje (exist_ok=True aby nepadlo ak uz tam je)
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
            predicted_noise = model(model_input)

            #spocitame chybu (loss) medzi predpovedou a skutocnym sumom
            loss = loss_fun(predicted_noise, noise) #MSELoss: meria priemerny stvorec ich rozdielu

            #backpropagation: vynulovat stare gradienty -> vyratat nove -> upravit vahy
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() #item() vytiahne obycajne cislo z tenzora

        avg_loss = total_loss / len(loader)
        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {avg_loss:.4f}")

        #kazdych 5 epoch ulozime priebezne vahy (checkpoint) aby sme neprisli o progres ak trening spadne alebo ho prerusime
        if (epoch + 1) % 5 == 0: #+1 lebo epoch zacina od 0, % 5 == 0 znamena delitelne 5 bezo zvysku
            torch.save(model.state_dict(), f"checkpoints/unet_epoch_{epoch+1}.pth")
            print(f"Checkpoint saved: checkpoints/unet_epoch_{epoch+1}.pth")

    #ulozenie natrenovanych vah
    torch.save(model.state_dict(), "test_unet_weights.pth")
    print("Model saved to test_unet_weights.pth")


if __name__ == "__main__":
    train()