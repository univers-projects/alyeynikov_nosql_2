# Semantic Search for Scientific Articles

Цей репозиторій містить пайплайн для побудови семантичного пошуку за науковими статтями: від сирих текстів до embeddings, векторного індексу, фільтрації, chunking і гібридного пошуку через Reciprocal Rank Fusion (RRF).

Мета проєкту - показати, чим векторний пошук відрізняється від повнотекстового і коли кожен підхід працює краще. У повнотекстовому пошуку система орієнтується на збіг токенів, термінів і фраз, тоді як у семантичному пошуку користувач може вводити запит природною мовою, а система знаходить релевантні документи навіть тоді, коли вони використовують інші слова. Для цього репозиторій послідовно проходить етапи підготовки даних, генерації embeddings, створення індексу, вибору метрики схожості, порівняння стратегій chunking і поєднання BM25 з векторним ранжуванням через RRF.

## Конфігурація

Усі параметри пайплайну винесені в environment variables. Почніть із шаблону:

```bash
cp .env.example .env
```

У `.env` потрібно вказати `PINECONE_API_KEY` і, за потреби, шлях до сирого arXiv snapshot через `ARXIV_INPUT_FILE`. Решта значень має робочі defaults: `PREPARED_PARQUET`, `EMBEDDING_MODEL`, `EMBEDDING_OUTPUT`, Pinecone index names, batch sizes, chunking settings і тестові запити. Реальний `.env`, `data/` та `embeddings/` не комітяться.

## 1.1. Завантаження і підготовка датасету

Для роботи використовується [arXiv Dataset на Kaggle](https://www.kaggle.com/datasets/Cornell-University/arxiv), який містить metadata наукових статей: `id`, `title`, `abstract`, `authors`, `categories`, `versions` і `update_date`. Повний файл має формат JSONL, тобто кожен рядок є окремим JSON-об'єктом. Для цього проєкту достатньо підмножини з 5 000-10 000 записів, тому скрипт обмежує обробку першими `10_000` валідними статтями.

Датасет можна завантажити через Kaggle CLI:

```bash
kaggle datasets download -d Cornell-University/arxiv
unzip arxiv.zip
```

Після розпакування потрібен файл `arxiv-metadata-oai-snapshot.json`. Скрипт `scripts/01_prepare_data.py` читає JSONL, пропускає записи без заголовка або анотації, бере основну категорію як перший елемент поля `categories`, визначає рік за першою версією статті і формує компактний parquet-файл:

```bash
uv run python scripts/01_prepare_data.py
```

Результат зберігається у `data/arxiv_subset.parquet`. У поточному запуску було підготовлено `10_000` статей; топ категорій включає `astro-ph`, `hep-th`, `hep-ph`, `quant-ph`, `gr-qc`, а всі записи в цій підмножині мають рік `2007`, бо взято перші 10 000 записів із початку arXiv snapshot. Сам parquet надалі використовується для генерації embeddings, локального порівняння метрик і побудови BM25-індексу.

Вивід скрипта:

![Вивід scripts/01_prepare_data.py](media/task_1.png)

## 1.2. Вибір інструментів

У цьому проєкті використовується Pinecone як керована векторна база даних, а `allenai/specter2_base` як модель для побудови embeddings наукових текстів.

### Pinecone, Qdrant і Chroma

Pinecone - це повністю керований cloud-сервіс для production-векторного пошуку. Його сильна сторона - мінімум операційної роботи: індекси, масштабування, фільтрація за metadata, semantic/full-text/hybrid search і production-навантаження покриваються сервісом. Це пропрієтарна managed-платформа, тому її варто обирати, коли важливі швидкий запуск, стабільна продуктивність, SLA і не хочеться підтримувати власну інфраструктуру. Для цього завдання Pinecone підходить, бо фокус роботи - embeddings, метрики, фільтри і порівняння пошуку, а не адміністрування бази.

Qdrant - open-source vector database під Apache 2.0, написана на Rust, з варіантами self-hosted, managed cloud, hybrid і private deployment. Я б обрав Qdrant, коли потрібен більший контроль над інфраструктурою, можливість запуску у власному VPC/on-premise, прозора open-source база і production-функції на кшталт payload filtering, sharding, replication та hybrid search. Chroma - теж open-source інструмент під Apache 2.0, зручний для локальної розробки, прототипів і невеликих RAG/semantic-search застосунків: його простіше підняти локально, але для високонавантаженого production-пошуку я б розглядав Pinecone або Qdrant.

### Чому SPECTER2, а не all-MiniLM-L6-v2

`all-MiniLM-L6-v2` є універсальною sentence-transformer моделлю, доброю для загального семантичного порівняння коротких текстів. Але корпус у цьому завданні складається з наукових статей, де важливі заголовок, анотація, цитатна близькість, терміни предметної області і пошук схожих papers. `allenai/specter2_base` спеціально створена для scientific document representations: картка моделі описує, що вона працює з комбінацією title + abstract або коротким textual query для downstream applications, а також навчалась на понад 6M triplets of scientific paper citations.

Картка моделі прямо перелічує формати задач, на яких навчався SPECTER2: "Classification", "Regression", "Proximity (Retrieval)", "Adhoc Search". Саме `Proximity (Retrieval)` і `Adhoc Search` відповідають нашому сценарію: користувач вводить природномовний запит, а система має знайти релевантні наукові статті навіть без точного збігу слів. Тому domain-specific модель для scientific papers є кращим вибором, ніж універсальна MiniLM-модель, яка не оптимізувалась саме під структуру і семантику наукових публікацій.

### Метрика схожості

У картці `allenai/specter2_base` я не знайшов окремого явного поля з рекомендованою метрикою схожості. Водночас модель описана як embedding-модель для retrieval-задач, а в цьому завданні embeddings генеруються з `normalize_embeddings=True`, тобто кожен вектор має одиничну довжину. Для таких векторів cosine similarity і dot product дають однакове ранжування, бо `cos(a, b) = a . b / (||a|| ||b||)`, а при `||a|| = ||b|| = 1` це просто `a . b`.

Тому Pinecone-індекс для цього пайплайну логічно створювати з метрикою `cosine` або, якщо всі embeddings гарантовано нормалізовані, з `dotproduct`. Важливо вибрати метрику до створення індексу, бо вона визначає, як Pinecone ранжує сусідів у векторному просторі. Невідповідна метрика може змінити порядок результатів: наприклад, без нормалізації dot product почне враховувати не лише напрямок вектора, а і його довжину, тому довші/масштабовані embeddings можуть отримати завищені scores.

Джерела: [Pinecone documentation](https://docs.pinecone.io/guides/get-started/overview), [Qdrant documentation](https://qdrant.tech/documentation/overview/), [Qdrant GitHub](https://github.com/qdrant/qdrant), [Chroma documentation](https://docs.trychroma.com/docs/overview/introduction), [allenai/specter2_base model card](https://huggingface.co/allenai/specter2_base), [allenai/specter2 model card](https://huggingface.co/allenai/specter2).

## 1.3. Отримання ембеддингів

Скрипт `scripts/02_embed.py` читає `data/arxiv_subset.parquet`, формує для кожної статті рядок `title + " [SEP] " + abstract`, кодує тексти моделлю `allenai/specter2_base` батчами і зберігає нормалізовані embeddings у `embeddings/embeddings.npy`. На macOS скрипт автоматично використовує `mps` з малим batch size, обмежує `max_seq_length` до 256 токенів, очищає MPS cache після кожного batch і пише результат на диск поступово, щоб менше навантажувати пам'ять.

Бережний запуск за замовчуванням:

```bash
uv run python scripts/02_embed.py
```

Якщо комп'ютер вільний і треба швидше, можна збільшити batch size або довжину контексту:

```bash
EMBEDDING_BATCH_SIZE=4 EMBEDDING_MAX_SEQ_LENGTH=512 EMBEDDING_SLEEP_SECONDS=0 uv run python scripts/02_embed.py
```

Косинусна схожість еквівалентна скалярному добутку для нормалізованих embeddings, бо загальна формула має вигляд `cos(a, b) = (a . b) / (||a|| * ||b||)`. Якщо обидва вектори мають одиничну довжину, тобто `||a|| = 1` і `||b|| = 1`, знаменник дорівнює 1, тому `cos(a, b) = a . b`. Саме тому при `normalize_embeddings=True` ранжування за cosine similarity і dot product буде однаковим або практично однаковим з урахуванням похибок float-обчислень.

Вивід скрипта:

![Вивід scripts/02_embed.py](media/task_2.png)

## Частина 2. Завантаження даних і метадані

Скрипт `scripts/03_load_to_pinecone.py` створює Pinecone-індекс `arxiv-papers`, якщо він ще не існує, читає `data/arxiv_subset.parquet` і `embeddings/embeddings.npy`, після чого завантажує 10 000 нормалізованих векторів батчами. За замовчуванням індекс створюється з dimension `768`, metric `cosine`, cloud `aws` і region `us-east-1`, бо цей регіон доступний на Pinecone Free plan. Якщо акаунт підтримує EU-регіони, можна змінити `PINECONE_REGION`, наприклад на `eu-west-1`.

Приклад конфігурації:

```bash
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
PINECONE_INDEX_NAME=arxiv-papers
```

Запуск:

```bash
uv run python scripts/03_load_to_pinecone.py
```

Для кожного запису формується id виду `paper_<номер>` і metadata: `arxiv_id`, `title`, `abstract`, `authors`, `year`, `category`. Поле `abstract` обрізається до 500 символів, а `authors` до 200 символів, бо Pinecone має обмеження на сумарний розмір metadata одного вектора. Повний текст анотації залишається в parquet-файлі, тому після пошуку можна підтягувати повний запис локально за id документа.

Вивід скрипта:

![Вивід scripts/03_load_to_pinecone.py](media/task_3.png)

## Частина 3. Пошукові запити

Скрипт `scripts/04_search.py` підключається до Pinecone-індексу `arxiv-papers`, завантажує `allenai/specter2_base`, кодує запит у нормалізований embedding і виконує semantic search. Далі він демонструє metadata filtering і локально порівнює три метрики на `embeddings/embeddings.npy`: cosine similarity, dot product і L2-distance.

Запуск:

```bash
uv run python scripts/04_search.py
```

Для базового запиту `"teaching machines to recognize objects in pictures"` Pinecone повернув топ результатів з id `paper_378`, `paper_3350`, `paper_4115`, `paper_610`, `paper_2240`. Локальне порівняння cosine і dot product повернуло однаковий топ-5: `paper_378`, `paper_3350`, `paper_4115`, `paper_610`, `paper_3181`. Невелика відмінність між Pinecone і локальним топом на останній позиції можлива через роботу векторного індексу і дрібні числові відмінності, але перші позиції збігаються.

Фільтр A шукає `"reinforcement learning"` у категорії `cs.LG` за останні 5 років відносно підмножини даних. Оскільки поточний parquet містить тільки записи `2007` року, cutoff обчислюється від максимуму в датасеті: `year >= 2002`. Тому приклад демонструє саме фільтрацію за `category=cs.LG`, а не сучасні статті. Фільтр B `year <= 2015` для цієї підмножини широкий, бо всі записи мають `year=2007`, тому результат майже збігається з чистим semantic search.

Cosine і dot product збігаються, бо embeddings були збережені з `normalize_embeddings=True`. Для одиничних векторів `cos(a, b) = (a . b) / (||a|| * ||b||)`, а `||a|| = ||b|| = 1`, тому cosine дорівнює скалярному добутку. У запуску `scripts/04_search.py` топ-5 для cosine і dot product повністю однаковий.

L2-distance у цьому запуску теж дала той самий топ-5, бо для одиничних векторів вона математично пов'язана з cosine: `||a - b||^2 = ||a||^2 + ||b||^2 - 2(a . b) = 2 - 2cos(a, b)`. Тому мінімізація L2-distance еквівалентна максимізації cosine similarity, якщо всі embeddings нормалізовані. На ненормалізованих векторах L2 могла б дати інший порядок, бо враховувала б не тільки напрямок, а й довжину векторів.

Якби embeddings не були нормалізовані, dot product перестав би бути еквівалентним cosine similarity: він би надавав перевагу векторам з більшою нормою, навіть якщо напрямок не найкраще збігається із запитом. Cosine залишився б метрикою кута між векторами, L2 почав би сильно залежати від масштабу, а результати трьох метрик могли б суттєво розійтися.

Вивід скрипта:

```text
=== Semantic search: 'teaching machines to recognize objects in pictures' ===
#1 score=0.828767 id=paper_378
Title: Capturing knots in polymers
Category: cond-mat.soft | Year: 2007.0

=== Filtered search A: 'reinforcement learning', category=cs.LG, year>=2002 ===
#1 score=0.778928 id=paper_9271
Title: A Novel Model of Working Set Selection for SMO Decomposition Methods

=== Metric comparison ===
Cosine top ids: ['paper_378', 'paper_3350', 'paper_4115', 'paper_610', 'paper_3181']
Dot product top ids: ['paper_378', 'paper_3350', 'paper_4115', 'paper_610', 'paper_3181']
L2 top ids: ['paper_378', 'paper_3350', 'paper_4115', 'paper_610', 'paper_3181']
Cosine and dot product top-5 identical: True
Cosine and L2 top-5 identical: True
```

Повний вивід збережено в [`media/task_4.log`](media/task_4.log).

## Частина 4. Chunking

Скрипт `scripts/05_chunking.py` вибирає 30 статей із найдовшими анотаціями, будує два набори chunks і завантажує їх в окремі Pinecone-індекси: `arxiv-chunks-fixed` і `arxiv-chunks-semantic`. У поточному датасеті найдовші abstract мають 299-338 слів, тому chunking демонструє принцип роботи на коротких наукових анотаціях, а не на великих PDF-документах.

Запуск:

```bash
uv run python scripts/05_chunking.py
```

У виконаному запуску було створено `151` fixed-size chunks і `130` semantic chunks. Fixed-size chunking використовує вікно `80` слів із overlap `20` слів. Semantic chunking розбиває текст на речення і групує їх до максимуму `90` слів, щоб не розривати зміст усередині речення. Після завантаження Pinecone показав `151` vectors в `arxiv-chunks-fixed` і `130` vectors в `arxiv-chunks-semantic`.

Скрипт виконує пошук за трьома тестовими запитами: `"topological quantum computation with anyons"`, `"neural networks for regression and learning"`, `"galaxy evolution and star formation"`. Для запиту про galaxy evolution обидві стратегії повернули релевантні astro-ph фрагменти, зокрема статті про Milky Way gas distribution, dark matter halo evolution, blue sequence galaxies і Lyman Break Galaxies. Semantic chunks у цьому прикладі читаються природніше, бо фрагменти починаються і закінчуються на межах речень.

Semantic chunking зазвичай дає більш осмислені chunks, бо зберігає речення цілими і групує пов'язані твердження в один фрагмент. Це важливо для embeddings: модель отримує завершену думку, а не випадковий відрізок, який починається або закінчується посеред пояснення. У наших результатах semantic chunks часто мають кращу читабельність у виводі, наприклад для star formation query вони містять повні речення про episodic star formation, luminosity function і red galaxies.

У fixed-size chunking випадки розрізаних речень є нормальним наслідком нарізання за кількістю слів. Наприклад, chunk може починатися зі слова `them.` або закінчуватися перед завершенням аргументу. Це може погіршувати embedding, бо частина контексту опиняється в сусідньому chunk, а поточний вектор представляє неповну думку. Overlap частково компенсує проблему, бо дублює слова на межі chunk-ів, але не гарантує збереження логічної структури.

Розмір overlap впливає на баланс між покриттям і вартістю. Більший overlap зменшує ризик втрати інформації на межі chunk-ів і допомагає, коли релевантний фрагмент перетинає boundary. Але він збільшує кількість chunks, розмір індексу, час embedding generation і кількість майже дубльованих результатів. Менший overlap дешевший і компактніший, але частіше втрачає контекст на межах. Для коротких анотацій достатньо малого overlap, а для довгих PDF або звітів overlap треба підбирати експериментально.

Вивід скрипта:

```text
Index already exists: arxiv-chunks-fixed
Index already exists: arxiv-chunks-semantic
Selected longest abstracts: 30
Word count range: 299-338
Fixed chunks: 151
Semantic chunks: 130
arxiv-chunks-fixed vector count: 151
arxiv-chunks-semantic vector count: 130

=== Fixed chunks search: 'galaxy evolution and star formation' ===
#1 score=0.826512 id=fixed_3924_0
Title: Dark matter in the Milky Way, II. the HI gas distribution as a tracer of the gravitational potential

=== Semantic chunks search: 'galaxy evolution and star formation' ===
#1 score=0.823701 id=semantic_3924_0
Title: Dark matter in the Milky Way, II. the HI gas distribution as a tracer of the gravitational potential
```

Повний вивід збережено в [`media/task_5.log`](media/task_5.log).

## Частина 5. Гібридний пошук

Скрипт `scripts/06_hybrid_search.py` будує локальний BM25-індекс за `title`, `abstract`, `authors` і `category`, підключається до Pinecone-індексу `arxiv-papers` для векторного пошуку і об'єднує результати через Reciprocal Rank Fusion (RRF). BM25 добре підхоплює точні слова, абревіатури та імена, а векторний пошук знаходить документи за близькістю змісту. RRF додає для кожного документа внесок `1 / (k + rank)` з кожного ранжованого списку і сортує документи за сумарним score.

Запуск:

```bash
uv run python scripts/06_hybrid_search.py
```

У запуску використовувалися `Candidate K = 20` і `RRF k = 60`. Для запиту `"BERT fine-tuning"` BM25 повернув фізичні статті з точним терміном `fine tuning`, наприклад `A New Measure of Fine Tuning`, тоді як vector search повернув більш розмиті математичні/обчислювальні збіги. Hybrid RRF підняв `A New Measure of Fine Tuning` на перше місце, бо цей документ був `bm25 rank=1` і також потрапив у vector candidates (`vector rank=18`).

Для `"Yann LeCun convolutional networks"` у поточній підмножині немає сильних документів саме про LeCun або CNN, тому BM25 зачепив `convolutional` у coding/network контексті, а vector search знайшов нейромережеві та network-related статті. Hybrid результат змішав обидва сигнали: першим став документ `Optimization in Gradient Networks`, який мав одночасно BM25 і vector підтримку (`bm25 rank=4`, `vector rank=6`). Це приклад того, як RRF підсилює документи, що не обов'язково перші в одному методі, але стабільно присутні в обох списках.

Для перефразованого запиту `"making computers understand human emotions from text"` найкращим виявився hybrid результат `On the Development of Text Input Method - Lessons Learned`, бо він був високим і в BM25 (`rank=1`), і у vector search (`rank=2`). BM25 добре спрацював через точне слово `text`, vector search додав ширші соціально-комунікаційні теми, а hybrid залишив документ, який мав підтримку обох методів.

У цих трьох прикладах hybrid search дав найстабільніший результат, коли релевантний документ мав хоча б помірну підтримку обох методів. BM25 був кращим для точного терміна `fine-tuning`, але міг помилятися через буквальні збіги в іншій предметній області. Vector search краще працював для перефразувань, але на цій підмножині іноді давав надто широкі семантичні збіги. RRF корисний тим, що не потребує нормалізувати BM25 і vector scores між собою: він використовує тільки позиції в рангах.

У поточному запуску top-5 hybrid переважно складався з документів, які вже були в top-5 BM25 або top-5 vector search. Водночас RRF може підняти документ, якого немає в top-5 жодного окремого методу, якщо він присутній на добрих позиціях в обох candidate списках, наприклад rank 6-10 у BM25 і vector одночасно. Саме для цього скрипт бере ширший `CANDIDATE_K=20`, а фінальний top-5 формується вже після fusion.

Параметр `k` в RRF контролює, наскільки сильно винагороджується верхня позиція. При `k=60` різниця між rank 1 і rank 10 згладжена, тому важливішою стає стабільна присутність документа у кількох списках. При `k=1` верхні місця отримують значно більший внесок, і RRF стає агресивнішим: документ на першій позиції одного методу може домінувати навіть без підтримки другого. Для production-пошуку `k` треба підбирати на validation queries, але `60` є поширеним консервативним значенням для стабільного fusion.

Порівняльна таблиця методів пошуку:

| Запит | BM25 top-1 | Vector search top-1 | Hybrid RRF top-1 |
|---|---|---|---|
| `BERT fine-tuning` | `A New Measure of Fine Tuning` (`paper_6243`, score `19.136485`) | `Misere quotients for impartial games: Supplementary material` (`paper_6406`, score `0.864535`) | `A New Measure of Fine Tuning` (`paper_6243`, RRF `0.029214`) |
| `Yann LeCun convolutional networks` | `On Punctured Pragmatic Space-Time Codes in Block Fading Channel` (`paper_281`, score `13.420233`) | `Multilayer Perceptron with Functional Inputs: an Inverse Regression Approach` (`paper_4213`, score `0.847941`) | `Optimization in Gradient Networks` (`paper_1143`, RRF `0.030777`) |
| `making computers understand human emotions from text` | `On the Development of Text Input Method - Lessons Learned` (`paper_3664`, score `21.608850`) | `Opinion Dynamics and Sociophysics` (`paper_4893`, score `0.828714`) | `On the Development of Text Input Method - Lessons Learned` (`paper_3664`, RRF `0.032522`) |

Вивід скрипта:

```text
Documents: 10000
Index: arxiv-papers
Model: allenai/specter2_base
Candidate K: 20
RRF k: 60

######## Query: 'BERT fine-tuning' ########
=== BM25 top-5 ===
#1 id=paper_6243 score=19.136485
Title: A New Measure of Fine Tuning

=== Vector top-5 ===
#1 id=paper_6406 score=0.864535
Title: Misere quotients for impartial games: Supplementary material

=== Hybrid RRF top-5 ===
#1 id=paper_6243 rrf_score=0.029214 (bm25 rank=1, vector rank=18)
Title: A New Measure of Fine Tuning
```

Повний вивід збережено в [`media/task_6.log`](media/task_6.log).

## Частина 6. Аналіз і висновки

Семантичний пошук і BM25 поводяться як два різні читачі одного корпусу. BM25 уважний до букв: він добре бачить точні терміни, абревіатури, імена та рідкісні слова. Це було помітно на запиті `"BERT fine-tuning"`: BM25 одразу знайшов статті з явним словосполученням `fine tuning`, наприклад `A New Measure of Fine Tuning` і `Fine-Tuning in Brane-antibrane Inflation`. Векторний пошук у цьому прикладі дав більш розмиті збіги, бо в нашій підмножині немає сильного корпусу сучасних NLP-статей про BERT. Натомість для запиту `"making computers understand human emotions from text"` векторний пошук краще відчув ширшу тему людської комунікації, уваги, соціальної динаміки й текстових інтерфейсів, тоді як BM25 сильно тримався за слово `text`. Загальне правило таке: якщо користувач шукає точний термін, формулу, назву методу, абревіатуру або автора, варто починати з BM25; якщо запит є перефразуванням, питанням природною мовою або описом ідеї без точних ключових слів, краще працює семантичний пошук. У реальній системі найздоровіший варіант - не обирати один метод назавжди, а поєднувати їх через hybrid search.

Розмір чанка впливає на те, скільки сенсу бачить embedding-модель за один раз. Якщо чанк занадто маленький, наприклад 10-15 слів, він часто перетворюється на уламок речення: є терміни, але немає причини, контексту і завершеної думки. Такий chunk може добре збігатися з окремим словом, але погано відповідати на змістовний запит. Якщо чанк занадто великий, наприклад 500+ слів, у ньому змішується кілька тем, і embedding стає усередненим портретом усього фрагмента: точний релевантний абзац може загубитися всередині великого вектора. У нашому запуску abstract були короткі, максимум близько 338 слів, тому chunking був радше навчальною демонстрацією. Semantic chunks виглядали природніше, бо зберігали речення цілими; fixed chunks іноді починалися з обірваних фраз на кшталт `them.`. Оптимального розміру для всіх задач немає: для коротких анотацій достатньо 80-120 слів, для довгих PDF часто потрібні більші chunks із overlap, а для точного question answering краще мати компактніші фрагменти, які не розмивають відповідь.

Метрика векторного індексу має відповідати тому, як побудовані embeddings. У цьому проєкті embeddings нормалізовані, тобто кожен вектор має довжину 1. Для двох одиничних векторів `a` і `b` зв'язок між L2 і cosine можна вивести напряму: `||a - b||^2 = ||a||^2 + ||b||^2 - 2(a . b)`. Оскільки `||a|| = 1` і `||b|| = 1`, отримуємо `||a - b||^2 = 2 - 2(a . b)`. А для одиничних векторів `a . b = cos(a, b)`, тому `||a - b||^2 = 2 - 2cos(a, b)`. Це означає, що чим більший cosine, тим менша L2-відстань; ранжування буде еквівалентним, тільки напрям сортування інший. Тому індекс з `euclidean` для нормалізованих embeddings не був би математично катастрофічним, але він менш прямо відповідає тому, як ми думаємо про semantic similarity. Небезпека починається тоді, коли embeddings не нормалізовані: dot product починає винагороджувати довжину вектора, L2 карає масштаб, а cosine дивиться переважно на напрямок. У такій ситуації неправильна метрика може тихо змінити якість пошуку, навіть якщо код формально працює.

З Pinecone Starter ми вже зіткнулися з практичним обмеженням: безкоштовний план не дозволив створити serverless index у європейському регіоні `aws/eu-west-1`, тому для виконання завдання довелося використати підтриманий регіон `us-east-1`. Інші можливі обмеження безкоштовного тіру - кількість індексів, доступні регіони, обсяг збережених векторів, пропускна здатність upsert/query і вартість metadata. Для 10 000 статей це не критично: embeddings мають розмір `10000 x 768`, індекс компактний, а батчевий upsert проходить без складної інфраструктури. Але для 10 мільйонів статей я б не завантажував усе одним простим скриптом. Потрібен був би production-пайплайн: потокова обробка даних, batch jobs для embeddings, контроль дедублікації, retry logic, versioned indexes, шардінг або namespaces за роками/категоріями, окреме сховище повних текстів, а в Pinecone - план із достатнім лімітом ресурсів і регіоном ближче до користувачів. Також я б не тримав великі metadata в індексі: у vector DB залишив би короткий title, ids, рік і категорію, а повні abstract/full text підтягувалися б з parquet/object storage/document database після пошуку.

## Загальний висновок

Ця робота показує, що пошук за науковими статтями - це не просто задача “знайти слово в тексті”. Наукова мова часто складна, стисла і непряма: одна стаття може говорити про learning, інша про optimization, третя про classification, але всі вони можуть відповідати на близьке за змістом питання. Саме тут векторний пошук додає те, чого бракує звичайному повнотекстовому пошуку: він дозволяє шукати не лише за буквами, а за ідеєю.

Водночас BM25 не втрачає цінності. Він залишається дуже сильним там, де важлива точність: назви методів, абревіатури, автори, спеціальні терміни. У наших прикладах було видно, що жоден метод не є “найкращим” сам по собі. Семантичний пошук ширше розуміє запит, але іноді занадто вільно трактує його. BM25 тримається ближче до тексту, але може пропустити релевантний документ, якщо автори використали інші слова. Hybrid search через RRF став компромісом між цими двома характерами: він не змушує обирати між точністю і змістом, а дозволяє їм підсилювати одне одного.

Окремо стало зрозуміло, що якість пошуку народжується не в одному рядку коду, а в низці дрібних інженерних рішень. Важливо, як очищені дані, як сформований текст для embedding-моделі, чи нормалізовані вектори, яка метрика вибрана в індексі, скільки metadata зберігається у Pinecone, як нарізаються chunks і чи не губиться сенс на межах фрагментів. Кожен із цих виборів трохи зміщує результат: або ближче до зрозумілого, корисного пошуку, або до формально працюючої, але слабкої системи.

У підсумку побудований пайплайн проходить повний шлях від сирого arXiv snapshot до практичного пошукового рушія: дані підготовлені, embeddings створені, вектори завантажені в Pinecone, фільтри працюють, chunks порівняні, BM25 і semantic search об'єднані через RRF. Це ще не production-система для всього arXiv, але вже достатньо жива модель реального пошуку: з обмеженнями, компромісами, помилками ранжування і місцями, де видно, як систему можна покращувати далі.
