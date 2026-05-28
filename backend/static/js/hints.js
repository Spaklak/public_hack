import { el } from './utils.js';

const HINTS = {
  // --- sections (10) ---
  'sec-u1':  { title: 'U1 · Структура', body: 'Размер датасета, типы колонок, обнаруженный режим (A1/A2/B/C) и label-колонка. Считается всегда.', source: 'METRICS.md § U1' },
  'sec-u2':  { title: 'U2 · Пропуски', body: 'Карта пропусков по колонкам и кандидаты на удаление (id-like / constant / mostly-missing).', formula: 'missing_pct = NaN_count / n_rows', source: 'METRICS.md § U2' },
  'sec-u3':  { title: 'U3 · Профили признаков', body: 'Распределение, кардинальность, выбросы (z>3) и базовые статистики по каждой колонке.', source: 'METRICS.md § U3' },
  'sec-u4':  { title: 'U4 · Дубликаты', body: 'kNN-поиск ближайших пар в нормализованном пространстве признаков. Точные < ε₁, почти-дубликаты в [ε₁, ε₂).', formula: 'd(x,y) = ||x − y|| / σ\nε₁ = 0.001  ·  ε₂ = 0.050', source: 'METRICS.md § U4' },
  'sec-u5':  { title: 'U5 · Качество объектов', body: 'Composite-скор Q для каждой строки: насколько объект «чистый».', formula: 'Q = 1 − 0.4·missing − 0.3·outliers − 0.2·invalid − 0.1·dup', source: 'METRICS.md § U5' },
  'sec-u6':  { title: 'U6 · Корреляции', body: 'Pearson по числовым признакам. |r|>0.9 → мультиколлинеарность, |r|>0.95 → возможный leakage с меткой.', source: 'METRICS.md § U6' },
  'sec-u8':  { title: 'U8 · Выбросы (IQR)', body: 'Метод Тьюки: для каждой числовой колонки считаются Q1, Q3, IQR = Q3 − Q1, границы [Q1 − k·IQR, Q3 + k·IQR]. Значения за пределами — выбросы. По умолчанию k = 1.5. Действие: удалить строки, у которых хотя бы одна колонка выпадает за границы.\n\nQ1/Q3 замораживаются на исходном распределении и наследуются между версиями — поэтому после «удалить выбросы» цифра становится 0 и не появляется снова от того, что IQR пересчитался на оставшихся точках.', formula: 'lower = Q1 − k·IQR\nupper = Q3 + k·IQR\nk = 1.5', source: 'METRICS.md § U8' },
  'u8-formula': { title: 'Граница IQR', body: 'Значение выпадает за пределы [Q1 − k·IQR, Q3 + k·IQR] — считается выбросом. Классический «забор Тьюки», устойчивый к самим выбросам (в отличие от z-score, чьи mean/std уже искажены ими).', formula: 'IQR = Q3 − Q1\nk = 1.5 → mild outlier\nk = 3.0 → far outlier' },
  'u8-low':     { title: 'Выбросы снизу', body: 'Объекты, у которых значение < Q1 − k·IQR. Длинный левый хвост распределения.' },
  'u8-high':    { title: 'Выбросы сверху', body: 'Объекты, у которых значение > Q3 + k·IQR. Длинный правый хвост распределения.' },
  'u8-z3':      { title: 'Z-score > 3', body: 'Кросс-проверка: сколько объектов выходят за 3σ от среднего. На сильно несимметричных распределениях расходится с IQR — норма.' },
  'sec-a15': { title: 'A1.5 · Дисбаланс классов', body: 'Насколько эмпирическое распределение классов отклоняется от целевого (по умолчанию uniform).', source: 'METRICS.md § A1.5' },
  'sec-a16': { title: 'A1.6 · Mutual Information', body: 'Информативность каждого признака относительно метки. Низкие значения → шум, очень высокие → leakage-подозрение.', formula: 'MI_norm(X) = MI(X, y) / max_MI', source: 'METRICS.md § A1.6' },
  'sec-a17': { title: 'A1.7 · Аномалии', body: 'IsolationForest: ансамбль из 200 случайных деревьев, каждое отделяет точки случайными split\'ами. Объекты, для которых нужно мало split\'ов чтобы изолироваться, — аномальные. Скор каждого объекта = -score_samples (выше = аномальнее), нормирован на p99 → score > 1 означает «выше 99-го перцентиля».', formula: 'IsolationForest(n_estimators=200, contamination="auto", random_state=42)\nscore = (-score_samples − min) / (p99 − min)', source: 'METRICS.md § A1.7' },
  'sec-a19': { title: 'A1.9 · Readiness', body: 'Сводный 0–100 — свойства самого датасета, 4 компонента. Информативность — гибрид: 0.6 · среднее top-5 MI + 0.4 · доля признаков с MI ≥ 0.05; так чистка шумных фичей реально двигает балл. «Обучаемость» (1 − P_err теневой модели) показывается отдельно и в композит не входит — это уже характеристика обученной модели, а не данных.', formula: '100·(0.275·balance + 0.225·uniqueness + 0.275·quality + 0.225·informativeness)\n\ninformativeness = 0.6·mean(top-5 MI/H(y)) + 0.4·share(MI≥0.05)', source: 'METRICS.md § A1.9' },

  // --- hero stats (4) ---
  'hero-rows':    { title: 'Строки', body: 'Количество строк после загрузки. Если CSV содержит > 200 000 строк, обрезается до лимита.', formula: 'n_rows = len(df)  ·  MAX_ROWS = 200 000' },
  'hero-cols':    { title: 'Колонки', body: 'Общее число колонок в загруженном CSV (включая label и игнорируемые).' },
  'hero-classes': { title: 'Классы', body: 'Число уникальных значений label-колонки. Заполняется только для классификации.' },
  'hero-elapsed': { title: 'Последний анализ', body: 'Время полного прогона пайплайна метрик. «восстановлено» — данные подтянуты из прошлой сессии без пересчёта.' },

  // --- key numbers (11) ---
  'readiness':    { title: 'Балл готовности', body: 'Сводный балл 0–100 по свойствам датасета. ≥80 — готов, 60–79 — требует работы, <60 — низкий. Обучаемость модели сюда не входит — показывается отдельно.', formula: '100·(0.275·balance + 0.225·uniqueness + 0.275·quality + 0.225·informativ.)', source: 'METRICS.md § A1.9' },

  // --- readiness components (A1.9) ---
  'rd-balance':         { title: 'Баланс классов', body: 'Насколько равномерно представлены классы метки. 1.0 — все классы одинаково часто; чем сильнее перекошен самый дефицитный класс, тем ниже балл.\n\nИсточник: B.balance — частоты классов в label-колонке.\n\nЧто двигает вверх: balance_classes (undersample/oversample), drop_column на «класс-шум». Сильный перекос (например 90/10) опускает балл ниже 0.5 даже при идеальных остальных компонентах.', formula: 'balance = 1 − max(deficit_per_class)\ndeficit_k = max(0, 1/K − freq_k) · K', source: 'METRICS.md § B.balance' },
  'rd-uniqueness':      { title: 'Уникальность строк', body: 'Доля строк, которые не являются точными дубликатами. 1.0 — все строки уникальны.\n\nИсточник: U1 (число строк) + U4 (число точных дубликатов в нормализованном пространстве признаков).\n\nЧто двигает вверх: remove_duplicates. Дубликаты опасны двумя вещами: завышают метрики модели (одни и те же строки попадают в train и test) и крадут capacity, который мог бы пойти на разнообразие.', formula: 'uniqueness = 1 − exact_duplicates / n_rows', source: 'METRICS.md § U4' },
  'rd-quality':         { title: 'Качество объектов', body: 'Средний скор «чистоты» по всем строкам. Каждый объект штрафуется за пропуски, выбросы, невалидные значения и факт дубликата. 1.0 — все строки идеальны.\n\nИсточник: U5.mean — среднее quality-скора по строкам.\n\nЧто двигает вверх: fill_missing, drop_outliers, remove_duplicates. Это «строко-уровневая» метрика — отражает, насколько в среднем строки пригодны для обучения.', formula: 'Q_row = 1 − 0.4·missing − 0.3·outliers − 0.2·invalid − 0.1·dup\nquality = mean(Q_row)', source: 'METRICS.md § U5' },
  'rd-informativeness': { title: 'Информативность признаков', body: 'Насколько признаки в принципе связаны с меткой. Гибрид из двух чисел:\n\n• 0.6 · среднее(top-5 MI / H(y)) — сила лучших признаков.\n• 0.4 · доля признаков с MI ≥ 0.05 — насколько чистый состав.\n\nИсточник: B.mutual_info — нормированные на энтропию метки взаимные информации.\n\nЧто двигает вверх: drop_column для шумных признаков (новая кнопка «Удалить ниже порога» в A1.6), фича-инжиниринг сильных признаков. Гибрид специально устроен так, чтобы чистка хвоста двигала балл — у среднего top-K такой реакции не было.', formula: 'info = 0.6 · mean(top-5 MI/H(y)) + 0.4 · share(MI ≥ 0.05)', source: 'METRICS.md § A1.6' },
  'rd-trainability':    { title: 'Обучаемость (теневая модель)', body: 'Насколько уверенно простая модель (LogReg, 5-fold OOF) предсказывает метку на этих данных. Не входит в композит готовности — это метрика обученной модели, а не свойство данных.\n\nИсточник: B.shadow.p_err.mean — средняя вероятность ошибки на out-of-fold предсказаниях.\n\nПочему вынесено отдельно: датасет может быть идеально чистым, но задача внутренне сложная (низкие MI, перекрывающиеся классы) — тогда модель будет ошибаться, что не значит «данные плохие». Смешивание этих двух вещей в одном балле раньше путало.', formula: 'trainability = 1 − mean(P_err)\nP_err — OOF predict_proba от LogReg + 5-fold CV', source: 'METRICS.md § B.shadow' },
  'u4-exact':     { title: 'Точные дубликаты', body: 'Строки, неотличимые в нормализованном пространстве признаков. Кандидаты на массовое удаление.', formula: 'count(d < ε₁), ε₁ = 0.001' },
  'u4-near':      { title: 'Почти-дубликаты', body: 'Очень похожие, но не идентичные строки. Требуют ручной проверки — могут быть валидной редкостью.', formula: 'count(ε₁ ≤ d < ε₂), ε₂ = 0.050' },
  'u4-uniq':      { title: 'Доля уникальных', body: 'Доля уникальных строк. → 1.00 после удаления точных дубликатов.', formula: '1 − exact_count / n_rows' },
  'u5-mean':      { title: 'Среднее качество', body: 'Среднее Q по всем строкам. Низкое значение — много объектов с пропусками, выбросами или невалидными категориями.', formula: 'mean(Q_i)' },
  'u5-formula':   { title: 'Формула Q', body: 'Композитный показатель качества строки. Каждый компонент — нормированный штраф [0..1].', formula: 'Q = 1 − 0.4·missing − 0.3·outliers − 0.2·invalid − 0.1·dup', source: 'METRICS.md § U5' },
  'a15-ir':       { title: 'Ratio дисбаланса (IR)', body: 'Отношение размера самого крупного класса к самому маленькому. 1 — идеал, >10 — сильный дисбаланс.', formula: 'max(p_emp) / min(p_emp)' },
  'a15-deficit':  { title: 'Макс. дефицит', body: 'Самый недопредставленный класс относительно целевой доли. Показывает, кому больше всего «не хватает» примеров.', formula: 'max_k(target_k − p_emp_k)' },
  'a17-90':       { title: 'Score > 1', body: 'Сколько объектов из топ-20 имеют IF-score > 1, т.е. лежат выше 99-го перцентиля по аномальности. Это приоритетные кандидаты на инспекцию: либо мусор, либо редкая ценная точка.' },
  'a17-mahal':    { title: 'Средний IF-score', body: 'Среднее значение IsolationForest-скора по всем точкам. Среднее сильно ниже 1 — большинство нормальные; высокое — много широко рассеянных точек.' },

  // --- U7 / Shadow section heads & metrics ---
  'sec-u7':         { title: 'U7 · Категориальные признаки', body: 'Для каждой категориалки: кардинальность, доля редких категорий, Cramér\'s V с меткой и рекомендованная стратегия кодирования (label / ohe / target / embedding / drop).', source: 'METRICS.md § U7' },
  'u7-cardinality': { title: 'Кардинальность', body: 'Число уникальных значений в колонке (без NaN). Главный фактор выбора кодирования: ≤30 — OHE, 30-200 — target или OHE+группировка, 200-1000 — embedding, >0.8 от N — вероятный ID.' },
  'u7-rare':        { title: 'Доля редких', body: 'Доля категорий с частотой < 1% от размера датасета. Если > 0.2 — стоит объединить редкие в "Other" перед OHE.', formula: 'count(freq < 0.01·N) / n_unique' },
  'u7-recommended': { title: 'Рекомендуемое кодирование', body: 'Авто-рекомендация по алгоритму из § U7. Клик на бейдж стратегии — развёрнутый совет (когда применять, плюсы, минусы, сниппет).', source: 'dataforge_actions_and_ai.md § 5.1' },

  'sec-shadow':     { title: 'B+ · Теневая модель', body: 'Out-of-fold вероятности из LogReg + 5-fold CV. На их основе считаются P_err, margin, энтропия и важность признаков (SHAP). Открывает A1.4 (P_err) и полный A1.9 readiness с честной чистотой разметки.', source: 'METRICS.md § B.shadow' },
  'shadow-perr':    { title: 'P_err', body: 'Вероятность того, что метка в данной строке ошибочна. В режиме B (без аннотаторов) считается как 1 − p_true, где p_true — out-of-fold вероятность истинного класса. P_err > 0.85 — высокий приоритет проверки.', formula: 'P_err_i = 1 − p_shadow[i, y_true_i]' },
  'shadow-margin':  { title: 'Margin', body: 'Разница между топ-1 и топ-2 вероятностями. Низкая margin = модель не уверена в выборе класса.', formula: 'margin_i = p_(1) − p_(2)' },
  'shadow-energy':  { title: 'Энтропия / нормированная', body: 'Нормированная энтропия предсказания. 0 — полностью уверена, 1 — равные шансы всех классов.', formula: 'energy_i = −Σ p·log(p) / log(K)' },
  'shadow-cv':      { title: 'Метрики CV', body: 'Метрики качества теневой модели: accuracy и macro F1 на out-of-fold предсказаниях. Низкое качество → P_err шумный, доверять с осторожностью.' },
  'shadow-shap':    { title: 'Важность признаков SHAP', body: 'Глобальная важность признаков по SHAP (среднее |SHAP value|). На LogReg использует shap.LinearExplainer. Per-row SHAP сохраняется в state.extras и будет видна в карточке объекта.', source: 'shap.LinearExplainer' },

  // --- Encoding strategies (clickable badges) ---
  'enc-label':         { title: 'Label encoding', body: 'Когда применять: бинарные признаки (да/нет, true/false) либо упорядоченные категории (size, rating, age_group). Колонка превращается в один числовой столбец.\n\nПлюсы: размерность X не растёт, линейные модели читают монотонность при наличии порядка.\nМинусы: на номинальных признаках (city, color) создаёт ложный порядок — distance-метрики, kNN и P_err начинают шуметь.', formula: 'df[col + "_enc"] = LabelEncoder().fit_transform(df[col].fillna("__MISSING__"))', source: 'dataforge_actions_and_ai.md § 5.2' },
  'enc-ohe':           { title: 'One-Hot encoding', body: 'Когда применять: номинальные категории, низкая / средняя кардинальность (≤ 30 уникальных). Стандартный выбор для табличного ML.\n\nПлюсы: нет ложного порядка, distance-метрики корректны.\nМинусы: размерность X растёт на N−1 колонок. На длинном хвосте даёт разреженность и переобучение.\n\nОпция: «объединить редкие в Other» при доле редких > 0.05 — резко уменьшает разреженность.', formula: 'pd.get_dummies(df, columns=[col], prefix=col)', source: 'dataforge_actions_and_ai.md § 5.3' },
  'enc-target':        { title: 'Target encoding', body: 'Когда применять: средняя/высокая кардинальность (30 < N ≤ 200) + сильная связь с меткой (Cramér\'s V ≥ 0.3). Кодируем категорию средним значением метки в группе.\n\nПлюсы: одна колонка вместо N (для бинарной задачи) или K−1 (для мультикласса).\nМинусы / риски: утечка без out-of-fold. Шум на редких категориях — обязательно сглаживание.\n\n⚠️ Критично: используем cross_val_predict (cv=5), иначе модель «подсмотрит» в train.', formula: 'kfold = KFold(5)\nfor tr, va in kfold.split(df):\n  means = df.iloc[tr].groupby(col)[y].mean()\n  encoded[va] = df.iloc[va][col].map(means)', source: 'dataforge_actions_and_ai.md § 5.4' },
  'enc-embedding':     { title: 'Target-conditional embeddings', body: 'Когда применять: очень высокая кардинальность (200 < N ≤ 1000) либо длинный хвост, особенно для мультикласса.\n\nДля каждой категории считаем вектор [P(class_1 | category), ..., P(class_K | category)] на cross-val — получаем K-мерный embedding с понятной интерпретацией.\n\nПлюсы: сохраняет семантику, размерность контролируется (K вместо N).\nМинусы: те же риски утечки что и target encoding — обязательный CV.', formula: 'для каждого class_k:\n  target_encode_cv(df, col, y == class_k)\n→ df[col + "_emb"] ∈ R^K', source: 'dataforge_actions_and_ai.md § 5.5' },
  'enc-drop_or_id':    { title: 'Удалить (вероятный ID)', body: 'Когда применять: nunique / N > 0.8 — почти каждое значение уникально, скорее всего это ID, хэш или timestamp. Информации для модели — ноль, кодирование только увеличит размерность.\n\nПлюсы: чистим X от мусора, ускоряем обучение, снижаем риск утечки через ID.\nАльтернатива: если это uuid аннотатора с осмыслом — кодировать через embedding по group-aggregated reliability.', source: 'dataforge_actions_and_ai.md § 5.1 + § 1.1' },
  'enc-label_ordered': { title: 'Упорядоченное label encoding', body: 'Когда применять: признак выглядит порядковым по имени (size, level, rating, risk, priority, age_group). Перед кодированием пользователь явно задаёт порядок значений (drag & drop в UI — появится позже).\n\nПлюсы: distance-метрики осмысленны, линейные модели читают монотонность.\nМинусы: при неправильном порядке — хуже чем обычный label.', source: 'dataforge_actions_and_ai.md § 5.2' },
};

export function mountHintIcons(root) {
  (root || document).querySelectorAll('[data-hint]:not(.hint-mounted)').forEach(node => {
    const id = node.getAttribute('data-hint');
    if (!HINTS[id]) return;
    node.classList.add('hint-mounted');
    const btn = document.createElement('button');
    btn.className = 'hint-icon';
    btn.type = 'button';
    btn.setAttribute('aria-label', 'Что показывает эта метрика');
    btn.textContent = 'i';
    node.appendChild(btn);
  });
}

// Popover system — initialized on import.
(function initHints() {
  let pop = null;
  let hoverTimer = null;
  let pinnedFor = null;
  let hoverFor  = null;

  function ensurePop() {
    if (pop) return pop;
    pop = el('div', { class: 'hint-popover', role: 'tooltip' });
    document.body.appendChild(pop);
    return pop;
  }
  function fill(data, isTip) {
    const p = ensurePop();
    p.innerHTML = '';
    if (data.title) p.appendChild(el('div', { class: 'hp-title' }, data.title));
    if (data.body)  p.appendChild(el('div', { class: 'hp-body'  }, data.body));
    if (!isTip && data.formula) p.appendChild(el('pre', { class: 'hp-formula' }, data.formula));
    if (!isTip && data.source)  p.appendChild(el('div', { class: 'hp-source'  }, data.source));
    p.classList.toggle('tip', !!isTip);
  }
  function position(anchor) {
    const p = ensurePop();
    p.style.visibility = 'hidden';
    p.classList.add('visible');
    const ar = anchor.getBoundingClientRect();
    const pr = p.getBoundingClientRect();
    const vw = window.innerWidth, vh = window.innerHeight;
    let top = ar.bottom + 6;
    if (top + pr.height + 8 > vh) top = Math.max(8, ar.top - pr.height - 6);
    let left = ar.left;
    if (left + pr.width + 8 > vw) left = vw - pr.width - 8;
    if (left < 8) left = 8;
    p.style.top  = top  + 'px';
    p.style.left = left + 'px';
    p.style.visibility = '';
  }
  function show(anchor, data, isTip) {
    fill(data, isTip);
    position(anchor);
    ensurePop().classList.add('visible');
  }
  function hide() { if (pop) pop.classList.remove('visible'); }
  function unpin() {
    if (!pinnedFor) return;
    const prev = pinnedFor.querySelector(':scope > .hint-icon');
    if (prev) prev.classList.remove('active');
    pinnedFor = null;
    hide();
  }

  document.addEventListener('mouseover', (e) => {
    const target = e.target.closest('[data-hint]');
    if (!target || !HINTS[target.getAttribute('data-hint')]) return;
    if (pinnedFor) return;
    if (hoverFor === target) return;
    hoverFor = target;
    clearTimeout(hoverTimer);
    const data = HINTS[target.getAttribute('data-hint')];
    hoverTimer = setTimeout(() => {
      if (!pinnedFor && hoverFor === target) show(target, data, true);
    }, 400);
  });
  document.addEventListener('mouseout', (e) => {
    const target = e.target.closest('[data-hint]');
    if (!target || target !== hoverFor) return;
    const to = e.relatedTarget;
    if (to && target.contains(to)) return;
    hoverFor = null;
    clearTimeout(hoverTimer);
    if (!pinnedFor) hide();
  });

  document.addEventListener('click', (e) => {
    const icon = e.target.closest('.hint-icon');
    if (icon) {
      e.stopPropagation();
      e.preventDefault();
      const host = icon.parentElement;
      const id = host && host.getAttribute('data-hint');
      const data = id && HINTS[id];
      if (!data) return;
      if (pinnedFor === host) { unpin(); return; }
      unpin();
      pinnedFor = host;
      icon.classList.add('active');
      show(icon, data, false);
      return;
    }
    if (pinnedFor && !e.target.closest('.hint-popover')) unpin();
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && pinnedFor) unpin();
  });

  function reposition() {
    if (!pinnedFor) return;
    const icon = pinnedFor.querySelector(':scope > .hint-icon');
    if (icon) position(icon);
  }
  window.addEventListener('resize', reposition);
  window.addEventListener('scroll', reposition, true);

  mountHintIcons();
})();
