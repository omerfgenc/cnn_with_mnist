const stages = [
  ["Input", "28 × 28 × 1", "Grayscale Image", "Her pikselin parlaklığı 0 ile 1 arasına ölçeklenir. Görüntü tek kanallıdır ve piksellerin konumu korunur.", "28 × 28 → 28 × 28 × 1", 0],
  ["Convolution 1", "28 × 28 × 32", "2 × (Conv2D · BatchNorm · ReLU)", "Art arda iki katmanda 32 adet 3 × 3 filtre, çizgileri ve kenarları arar. Her evrişimden sonra normalizasyon ve ReLU uygulanır.", "28 × 28 × 1 → 28 × 28 × 32", 9824],
  ["Pooling 1", "14 × 14 × 32", "MaxPooling2D · Dropout", "Her 2 × 2 bölgedeki en yüksek değer seçilir. Eğitim sırasında Dropout, değerlerin %25’ini rastgele sıfırlar.", "28 × 28 × 32 → 14 × 14 × 32", 0],
  ["Convolution 2", "14 × 14 × 64", "2 × (Conv2D · BatchNorm · ReLU)", "İki evrişim katmanındaki 64 adet 3 × 3 filtre, önceki özellikleri birleştirerek kıvrımlar gibi daha karmaşık şekilleri tanır.", "14 × 14 × 32 → 14 × 14 × 64", 55936],
  ["Pooling 2", "7 × 7 × 64", "MaxPooling2D · Dropout", "2 × 2 havuzlama ile her özellik haritası 7 × 7 piksele iner. Bu aşamada da eğitim sırasında %25 Dropout uygulanır.", "14 × 14 × 64 → 7 × 7 × 64", 0],
  ["Flatten", "3.136", "Flatten", "64 özellik haritasındaki 49’ar değer tek bir vektörde sıralanır. Böylece tam bağlantılı katmana 3.136 girdi iletilir.", "7 × 7 × 64 → 3.136", 0],
  ["Dense", "128", "Dense · BatchNorm · ReLU · Dropout", "128 nöron, görüntüden çıkarılan özellikleri bir araya getirir. Eğitimde bu katmanda %40 Dropout uygulanır.", "3.136 → 128", 402048],
  ["Output", "10", "Dense · Softmax", "Softmax, son katmanın 10 skorunu olasılıklara dönüştürür. En yüksek olasılığa sahip rakam modelin tahminidir.", "128 → 10", 1290]
];

function diagram(i) {
  const count = [1, 4, 4, 6, 6, 1, 1, 1][i];
  const size = [64, 64, 44, 44, 30, 92, 60, 36][i];
  const width = i < 5 ? size * .78 : 12;
  let shapes = "";
  for (let k = 0; k < count; k++) {
    const x = 60 - width / 2 + (k - (count-1) / 2) * 8;
    shapes += `<rect x="${x}" y="${80 - size / 2}" width="${width}" height="${size}" rx="3" fill="currentColor" fill-opacity=".16" stroke="currentColor" stroke-width="1.6"/>`;
  }
  const link = i === 7 ? "" : '<path d="M106 80h28m-6-6 6 6-6 6" fill="none" stroke="#bbb4da" stroke-width="2"/>';
  return `<svg viewBox="0 0 120 160" aria-hidden="true"><g transform="translate(0 24) skewY(-22)">${shapes}</g>${link}</svg>`;
}

export function renderArchitecture(network, detail) {
  stages.forEach(([name, size, layers, info, shape, params], i) => {
    const button = document.createElement("button");
    button.innerHTML = `${diagram(i)}<strong lang="en">${name}</strong><span>${size}</span>`;
    const panel = document.createElement("section");
    panel.innerHTML = `
        <div><h3>${layers}</h3><p>${info}</p></div>
        <dl><dt>Boyut değişimi</dt><dd>${shape}</dd></dl>
        <dl><dt>Parametre</dt><dd>${params.toLocaleString("tr-TR")}</dd></dl>`;
    detail.append(panel);
    button.onclick = () => {
      for (const b of network.children) b.setAttribute("aria-pressed", b === button);
      for (const item of detail.children) item.setAttribute("aria-hidden", item !== panel);
    };
    network.append(button);
  });
  network.children[1].click();
}
