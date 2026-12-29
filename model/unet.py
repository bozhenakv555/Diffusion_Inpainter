import torch
import torch.nn as nn


#zakladny stavebny blok siete: dve 3x3 konvolucie s relu aktivaciou za sebou
#na obrazku z clanku su to tie tmavomodre sipky
class DoubleConvReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__() #zavola konstruktor rodicovskej triedy nn.Module aby pytorch sledoval vahy
        #nn.Sequential pospaja vrstvy do jedneho potrubia - idu pekne po poradi za sebou
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1), #3x3 okienko, padding=1 zachova vysku a sirku
            nn.ReLU(inplace=True), #zaporne cisla da na 0, kladne necha (inplace setri pamat)
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1), #druha 3x3 konvolucia, uz len doladuje priznaky
            nn.ReLU(inplace=True),
        )

    #spusti sa automaticky ked niekde zavolame self.enc(x)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


#hlavna trieda U-Net
class UNet(nn.Module):
    def __init__(self, in_ch: int = 8, out_ch: int = 3):
        super().__init__() #nn.Module - parent
        #in_ch=8: x_t(3) + x_masked(3) + mask(1) + normalizovany cas t(1)
        #out_ch=3: predpovedany rgb sum (3 kanaly)

        #1. encoder (lava strana - cesta nadol)
        self.enc1 = DoubleConvReLU(in_ch, 64) #128x128 (vyrez z pov. obr.): z 8 kanalov spravi 64
        self.enc2 = DoubleConvReLU(64, 128) #64x64: z 64 kanalov spravi 128
        self.enc3 = DoubleConvReLU(128, 256) #32x32: 256 kanalov
        self.enc4 = DoubleConvReLU(256, 512) #16x16: 512 kanalov
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) #cervena sipka: zmensi vysku a sirku na polovicu

        #2. bottleneck (spodok pismena U)
        self.bottleneck = DoubleConvReLU(512, 1024) #8x8: najmensi obrazok ale najviac kanalov (1024) (siroky kontext)

        #3. decoder (prava strana - cesta nahor)
        self.up4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2) #zelena sipka (UpConv): zvacsi obrazok 2x + spatne zmensi pocet kanalov
        self.dec4 = DoubleConvReLU(1024, 512) #vstup je 1024 lebo zlepime 512(skip connection <-enc4) + 512(up4)

        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2) #zelena sipka (UpConv): zvacsi obrazok 2x + spatne zmensi pocet kanalov
        self.dec3 = DoubleConvReLU(512, 256) #vstup je 512 lebo zlepime 256(skip connection <-enc3) + 256(up3)
                
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2) #zelena sipka (UpConv): zvacsi obrazok 2x + spatne zmensi pocet kanalov
        self.dec2 = DoubleConvReLU(256, 128) #vstup je 256 lebo zlepime 128(skip connection <-enc2) + 128(up2)

        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2) #zelena sipka: zvacsi obrazok 2x
        self.dec1 = DoubleConvReLU(128, 64) #vstup je 128 lebo zlepime 64(skip connection <-enc1) + 64(up1)

        #4. vystupna vrstva (tyrkysova sipka: conv 1x1)
        self.out_conv = nn.Conv2d(64, out_ch, kernel_size=1) #premeni 64 kanalov na finalne 3 rgb kanaly

    #definuje presnu cestu dat cez siet ked zavolame model(x)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        #encoder: ulozime si skip1 az skip4 pred kazdym zmensenim
        skipenc1 = self.enc1(x) #[B, 64, 128, 128]
        x = self.pool(skipenc1) #[B, 64, 64, 64]

        skipenc2 = self.enc2(x) #[B, 128, 64, 64]
        x = self.pool(skipenc2) #[B, 128, 32, 32]

        skipenc3 = self.enc3(x) #[B, 256, 32, 32]
        x = self.pool(skipenc3) #[B, 256, 16, 16]

        skipenc4 = self.enc4(x) #[B, 512, 16, 16]
        x = self.pool(skipenc4) #[B, 512, 8, 8]

        #bottleneck
        x = self.bottleneck(x) #[B, 1024, 8, 8]

        #decoder: zvacsit -> prilepit skip connection (dim=1 su kanaly) -> doubleconv
        x = self.up4(x) #[B, 512, 16, 16]
        x = torch.cat([skipenc4, x], dim=1) #[B, 1024, 16, 16]
        x = self.dec4(x) #[B, 512, 16, 16]

        x = self.up3(x) #[B, 256, 32, 32]
        x = torch.cat([skipenc3, x], dim=1) #[B, 512, 32, 32]
        x = self.dec3(x) #[B, 256, 32, 32]
        
        x = self.up2(x) #[B, 128, 64, 64]
        x = torch.cat([skipenc2, x], dim=1) #[B, 256, 64, 64] - siva sipka (copy and concat)
        x = self.dec2(x) #[B, 128, 64, 64]

        x = self.up1(x) #[B, 64, 128, 128]
        x = torch.cat([skipenc1, x], dim=1) #[B, 128, 128, 128] - siva sipka (copy and concat)
        x = self.dec1(x) #[B, 64, 128, 128]

        #finalna 1x1 konvolucia na ziskanie 3 kanaloveho vystupu (sumu)
        return self.out_conv(x) #[B, 3, 128, 128]


#rychly test ked spustime priamo: python model/unet.py
if __name__ == "__main__":
    model = UNet(in_ch=8, out_ch=3) #vytvori objekt siete
    fake_input = torch.randn(2, 8, 128, 128) #2 nahodne "obrazky", 8 kanalov, 128x128 px
    out = model(fake_input) #potajomky zavola model.forward(fake_input)(pomocou model.__call__)
    print("Input shape: ", fake_input.shape) #ma byt [2, 8, 128, 128]
    print("Output shape:", out.shape) #ma byt [2, 3, 128, 128]

    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")