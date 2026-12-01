# Gazebo Otonom Araç Simülasyonu

Gazebo Harmonic üzerinde çalışan bu proje, TurtleBot3 Waffle ile bir parkurda otonom sürüşü simüle eder. Araç, belirlenen rota noktalarını takip eder, kamera görüntüsünden trafik levhalarını tanır ve algıladığı levhaya göre durma, yavaşlama veya park iznini güncelleme gibi kuralları uygular.

## Simülasyonda neler var?

- **Kamera ile levha tanıma.** Terminalde algılanan levhanın adı ve uygulanan kural gösterilir. DUR levhası algılandığında araç üç saniye bekler.
- **Parkur görevleri.** Araç, trafik ışığında yeşili kamerayla doğrular ve park iznini levhaya göre değerlendirir.
- **LiDAR ile engel algılama.** Araç önünde engel algıladığında bekler.
- **Alternatif test sahneleri.** Tekli ve çoklu DUR senaryoları ile levhaların farklı konumlara yerleştirildiği pistler bulunur.

![Gazebo simülasyonundan bir kamera karesi](levha-kamera-tt-26a.png)

## Çalıştırma

**Gereksinimler** · Ubuntu veya Gazebo arayüzünü açabilen bir Ubuntu/WSL2 ortamı, Gazebo Harmonic, Python 3, Gazebo Transport 13 ve Messages 10 Python bağlayıcıları ve TurtleBot3 Gazebo model dosyaları.

Her iki terminali de proje klasöründe aç. Aşağıdaki örnek, TurtleBot3 modellerinin `~/turtlebot3_simulations/turtlebot3_gazebo/models` altında bulunduğunu varsayar. Modeller başka bir dizindeyse komuttaki yolu değiştir.

İlk terminalde Gazebo'yu sol şeritten başlayan levha testi sahnesiyle aç.

```bash
export GZ_SIM_RESOURCE_PATH="$PWD:$HOME/turtlebot3_simulations/turtlebot3_gazebo/models${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"
gz sim pist-levha-test-3.sdf
```

İkinci terminalde, Gazebo'da açtığın sahnenin aynısını denetleyiciye ver.

```bash
python3 otonom_parkur.py --levha-testi --sahne pist-levha-test-3.sdf
```

Gazebo'da **Play** düğmesine bas. Algılama ve uygulama mesajlarını ikinci terminalde takip edebilirsin. Denetleyiciyi durdurmak için `Ctrl+C` kullan.

### Yalnızca DUR levhasını deneme

İlk terminalde `gz sim pist-sadece-dur.sdf`, ikinci terminalde `python3 otonom_parkur.py --sadece-dur` komutunu çalıştır. Gazebo model yolu için yukarıdaki `GZ_SIM_RESOURCE_PATH` ayarını kullan.

## Proje dosyaları

| Dosya veya klasör | İçerik |
| --- | --- |
| [otonom_parkur.py](otonom_parkur.py) | Araç kontrolü, kamera ve LiDAR verilerinin işlenmesi, parkur görevleri |
| [trafik_levhalari.py](trafik_levhalari.py) | Levha tanıma ve kamera görüntüsü işleme |
| [gorev_senaryosu.py](gorev_senaryosu.py) | Parkur sahnesi üretimi ve başlangıç profilleri |
| [tabela_testi.py](tabela_testi.py) | Levhaları tek tek sınayan kamera testi |
| [dur_egit.py](dur_egit.py), [levha_egit.py](levha_egit.py) | Algılama modelleri için eğitim betikleri |
| [dur_model.json](dur_model.json), [levha_model.json](levha_model.json) | Algılama sırasında yüklenen model dosyaları |
| [pist-gorevler.sdf](pist-gorevler.sdf), [pist-levha-test-2.sdf](pist-levha-test-2.sdf), [pist-levha-test-3.sdf](pist-levha-test-3.sdf) | Görev pisti ve alternatif levha yerleşimleri |
| [pist/](pist/), [levha_testi/](levha_testi/) | Pist ve levha modelleri, levha tanıma şablonları |
