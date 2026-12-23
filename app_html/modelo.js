// Reproduce en el navegador el preprocesamiento y la regresión logística del proyecto.
// Usa los parámetros de datos_modelo.js (variable MODELO), exportados desde el pipeline de scikit-learn.

// Agrupación de categorías nominales: mismos grupos que src/preprocessing.py.
const GRUPOS_CATEGORIAS = {
  fuente_agua: {11: 'Red_publica', 12: 'Red_publica', 13: 'Red_publica', 21: 'Fuente_natural', 22: 'Fuente_natural',
                41: 'Fuente_natural', 43: 'Fuente_natural', 51: 'Fuente_natural', 71: 'Embotellada',
                61: 'Cisterna_otro', 96: 'Cisterna_otro'},
  tipo_banio: {11: 'Red_publica', 12: 'Red_publica', 21: 'Mejorado_sin_red', 22: 'Mejorado_sin_red',
               23: 'No_mejorado', 24: 'No_mejorado', 96: 'No_mejorado', 31: 'Sin_servicio', 32: 'Sin_servicio'},
  material_piso: {11: 'Tierra', 21: 'Madera', 34: 'Cemento_ladrillo', 31: 'Acabado', 32: 'Acabado', 33: 'Acabado',
                  96: 'Otro_sin_dato'},
};

// Las columnas transformadas se suman a la variable de negocio de la que provienen.
const GRUPOS_EXPLICACION = {
  'Edad del niño': ['edad_meses_hijo', 'menor_24_meses'],
  'Hemoglobina de la madre': ['hemoglobina_madre', 'anemia_madre'],
  'Índice de riqueza': ['indice_riqueza'],
  'Altitud': ['altitud_metros'],
  'Talla para la edad': ['z_score_talla_edad', 'desnutricion_cronica'],
  'Peso para la talla': ['z_score_peso_talla'],
  'Educación de la madre': ['nivel_educativo_madre'],
  'Edad de la madre': ['edad_madre'],
  'Composición del hogar': ['cantidad_personas_hogar', 'menores_5_anios_hogar', 'proporcion_menores_5'],
  'Sexo del niño': ['sexo_mujer'],
  'Área de residencia': ['area_rural'],
  'Fuente de agua': ['fuente_agua_'],
  'Tipo de baño': ['tipo_banio_'],
  'Material del piso': ['material_piso_'],
};

const falta = v => v === null || v === undefined || Number.isNaN(v);

function construirFeatures(x) {
  const f = {...x};
  for (const [col, mapa] of Object.entries(GRUPOS_CATEGORIAS)) {
    const clave = falta(x[col]) ? null : String(Math.round(Number(x[col])));
    f[col] = (clave !== null && mapa[clave]) || 'Otro_sin_dato';
  }
  const embarazada = Number(x.madre_embarazada) === 1;
  f.anemia_madre = falta(x.hemoglobina_madre) ? NaN : (x.hemoglobina_madre < (embarazada ? 11 : 12) ? 1 : 0);
  f.proporcion_menores_5 = x.menores_5_anios_hogar / x.cantidad_personas_hogar;
  f.menor_24_meses = x.edad_meses_hijo < 24 ? 1 : 0;
  f.desnutricion_cronica = x.z_score_talla_edad < -2 ? 1 : 0;
  f.area_rural = Number(x.tipo_residencia) === 2 ? 1 : 0;
  f.sexo_mujer = Number(x.sexo_hijo) === 2 ? 1 : 0;
  return f;
}

function yeoJohnson(x, l) {
  if (x >= 0) return Math.abs(l) < 1e-12 ? Math.log1p(x) : (Math.pow(x + 1, l) - 1) / l;
  return Math.abs(l - 2) < 1e-12 ? -Math.log1p(-x) : -(Math.pow(1 - x, 2 - l) - 1) / (2 - l);
}

// Devuelve el vector transformado en el mismo orden que MODELO.columnas.
function transformar(x) {
  const f = construirFeatures(x);
  const salida = [];
  for (const b of MODELO.bloques) {
    b.columnas.forEach((col, i) => {
      if (b.nombre === 'nominal') {
        b.categorias[i].forEach(cat => { if (cat !== b.omitida[i]) salida.push(f[col] === cat ? 1 : 0); });
        return;
      }
      let v = Number(f[col]);
      if (falta(f[col]) || Number.isNaN(v)) v = b.imputar[i];
      if (b.nombre === 'potencia') v = (yeoJohnson(v, b.lambdas[i]) - b.media[i]) / b.escala[i];
      else if (b.nombre === 'robusto') v = (v - b.centro[i]) / b.escala[i];
      else if (b.nombre === 'estandar') v = (v - b.media[i]) / b.escala[i];
      else if (b.nombre === 'ordinal') v = (v - b.minimo[i]) / (b.rango[i] || 1);
      salida.push(v);
    });
  }
  return salida;
}

const sigmoide = z => 1 / (1 + Math.exp(-z));

function predecir(x) {
  const t = transformar(x);
  const z = t.reduce((s, v, i) => s + v * MODELO.coeficientes[i], MODELO.intercepto);
  return sigmoide(z);
}

// Aporte de cada variable de negocio: coeficiente × (valor transformado − promedio de entrenamiento).
// En una regresión logística equivale a los valores SHAP con variables independientes.
function contribuciones(x) {
  const t = transformar(x);
  const aporte = t.map((v, i) => MODELO.coeficientes[i] * (v - MODELO.promedio_entrenamiento[i]));
  return Object.entries(GRUPOS_EXPLICACION).map(([grupo, prefijos]) => {
    const total = MODELO.columnas.reduce((s, c, i) =>
      s + (prefijos.some(p => c === p || (p.endsWith('_') && c.startsWith(p))) ? aporte[i] : 0), 0);
    return {grupo, valor: total};
  }).sort((a, b) => Math.abs(b.valor) - Math.abs(a.valor));
}

function decil(p) {
  return MODELO.deciles.filter(d => p >= d).length + 1;
}

// Métricas del conjunto de prueba para un umbral, a partir del conteo por intervalos de 0,001.
function metricas(modelo, umbral) {
  const h = MODELO.hist[modelo], k = Math.round(umbral * 1000);
  let vp = 0, fp = 0, fn = 0, vn = 0;
  for (let i = 0; i < 1000; i++) {
    if (i >= k) { vp += h.pos[i]; fp += h.neg[i]; } else { fn += h.pos[i]; vn += h.neg[i]; }
  }
  return {vp, fp, fn, vn, recall: vp / (vp + fn), precision: vp / Math.max(vp + fp, 1),
          especificidad: vn / (vn + fp), fpr: fp / (fp + vn), tamizados: (vp + fp) / (vp + fp + fn + vn)};
}

// Curva ROC y Precisión-Recall recorriendo todos los umbrales.
function curvas(modelo) {
  const roc = [], pr = [];
  for (let k = 1000; k >= 0; k -= 2) {
    const m = metricas(modelo, k / 1000);
    roc.push([m.fpr, m.recall]);
    if (m.vp + m.fp > 0) pr.push([m.recall, m.precision]);
  }
  return {roc, pr};
}

// Casos que detecta el modelo si tamiza al mismo número de niños que la regla "menor de 24 meses".
function mismoPresupuesto(modelo) {
  const h = MODELO.hist[modelo], cupo = MODELO.regla_24m.vp + MODELO.regla_24m.fp;
  let usados = 0, casos = 0;
  for (let i = 999; i >= 0 && usados < cupo; i--) {
    const n = h.pos[i] + h.neg[i];
    const parte = Math.min(1, (cupo - usados) / Math.max(n, 1));
    casos += h.pos[i] * parte; usados += n * parte;
  }
  return {cupo, modelo: Math.round(casos), regla: MODELO.regla_24m.vp};
}

if (typeof module !== 'undefined') module.exports = {predecir, transformar, contribuciones, metricas, curvas, mismoPresupuesto, decil};
