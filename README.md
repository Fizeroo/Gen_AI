# Tian Shan Trail Assistant

Локальный помощник для первого похода в Кыргызстане. Начните с места и вопроса обычными словами. Чат запомнит параметры, которые вы назвали, и соберёт карточку прогулки. В отдельном разделе можно сравнить модельные оценки для исторических гималайских экспедиций.

**Пример диалога**

> Хочу впервые сходить в Ала-Арчу.

Ассистент предлагает рассмотреть короткую прогулку от Альплагеря и спрашивает, сколько времени есть и когда планируется поездка.

> На три часа, в субботу.

Появляется карточка Ала-Арчи с этим временем, коротким вариантом к «Разбитому сердцу», списком вещей и проверками доступа, состояния тропы и обратной дороги. Карточку можно скачать. [Сайт парка о маршрутах](https://alaarchapark.com/trails)

Чат понимает русский, английский и часть кыргызских формулировок. Например, «Ала-Арчага биринчи жолу барам» и «Ишемби күнү үч саат». Документы могут открываться на языке оригинала.

## Windows

Установите обычный Windows Python 3.14. Выполните в PowerShell:

```powershell
git clone https://github.com/Fizeroo/Gen_AI.git
cd Gen_AI
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\start.cmd
```

Откройте http://127.0.0.1:8518. Для остановки нажмите Ctrl+C в терминале. Если порт занят, запустите `.\start.cmd 8519` и откройте http://127.0.0.1:8519. Терминал с приложением должен оставаться открытым. Форма прогноза работает и при выключенном сервере документов.

## LM Studio и материалы для чата

1. Установите [LM Studio для Windows](https://lmstudio.ai/download). В Discover загрузите [Qwen3-4B-Instruct-2507 Q4_K_M](https://huggingface.co/DhruvalLabs/Qwen3-4B-Instruct-2507-GGUF) и [multilingual-e5-small Q8_0 от janusz-bit](https://huggingface.co/janusz-bit/multilingual-e5-small-gguf). В Developer загрузите обе модели и запустите Local Server на порту 1234 с выключенным Serve on Local Network.
2. Задайте контекст Qwen 8192, параллельность 1 и контекст E5 512. Получите идентификаторы через `(Invoke-RestMethod http://127.0.0.1:1234/v1/models).data.id`. Подставьте ID из ответа сервера. В проверенной конфигурации использовались:

   ```powershell
   $env:LM_STUDIO_CHAT_MODEL = "qwen3-4b-instruct-2507"
   $env:LM_STUDIO_EMBED_MODEL = "multilingual-e5-small"
   $env:LM_STUDIO_EMBED_FAMILY = "e5"
   .\start.cmd
   ```

3. Скачайте командный [RAG_project.zip](https://drive.google.com/file/d/12Xc3vCUfKToy4XAfTTbgUKSPOrqFFSkv/view) с разрешённым доступом. Распакуйте корпус из ZIP в корне проекта:

   ```powershell
   tar.exe -xf "C:\путь\к\RAG_project.zip" --strip-components 1 RAG_project/docs
   ```

   [Настройка, источники и оценка RAG](RAG.md). При отсутствии материалов или сервера чат показывает технический статус.

## Notebook

Скачайте [members.csv](https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-09-22/members.csv) и [peaks.csv](https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-09-22/peaks.csv), если условия источника разрешают использование. Поместите их в `data/` и сверьте хэши с [карточкой данных](DATASET_CARD.md). Откройте [06_ml_summit.ipynb](06_ml_summit.ipynb) в Jupyter или загрузите в Colab вместе с CSV, `summit.py` и `models/summit_forest.npz`, сохранив структуру папок. Для локального Jupyter-кернела:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements_notebook.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name tian-shan --display-name "Python (Tian Shan)"
.\.venv\Scripts\python.exe -c "import nbformat; from nbclient import NotebookClient; n=nbformat.read('06_ml_summit.ipynb',4); NotebookClient(n,kernel_name='tian-shan',timeout=600).execute(); print('Notebook OK')"
```

## Проверка и защита

```powershell
.\.venv\Scripts\python.exe classifier.py
.\.venv\Scripts\python.exe -m unittest discover -v
```

Минутное демо. Введите два сообщения из примера выше и скачайте карточку. Перейдите в «Сравнить исторические экспедиции», оставьте профиль 8000 м, весна, M, восходитель и сравните возраста 60 и 70. Кнопка «Спросить: как набирать высоту ночёвки» добавляет к модельной оценке ответ по материалам CDC.

![Главный экран планирования похода](screenshots/wide-start.png)

Полный прогон одиночных вопросов использует тот же обработчик первого сообщения, что и чат. Запустите LM Studio и импортируйте документы по инструкции выше.

```powershell
New-Item -ItemType Directory -Force .local-models | Out-Null
.\.venv\Scripts\python.exe evaluate_rag.py --dialogue --cases gold.csv --output .local-models/gold.json
.\.venv\Scripts\python.exe evaluate_rag.py --dialogue --cases holdout.json --output .local-models/holdout.json
```

Скрипт пишет ответы, статусы, источники и время. Статусы и совпадения URL помогают найти случаи для ручной проверки. Итоговый балл учитывает смысл ответа и поддержку источником.

У модели диапазон высоты 5407–8850 м и возраста 15–80 лет. Используйте сравнение входов как объяснение чувствительности модели. Для планирования реального восхождения важны местные условия и опыт команды.

- [Описание для клиента](CLIENT.md), [инструкция Client Day](CLIENT_DAY.md) и [журнал](break_log.csv).
- [Сценарий защиты](DEFENSE.md) и [карточка данных](DATASET_CARD.md).
- [Проверка нового диалога](PRODUCT_VALIDATION.md) и [аудит экспедиционной модели](ML_AUDIT.md).
- [Отчёт Claude о выпуске и известных ограничениях](CLAUDE_PRODUCT_REPORT.md).
- [Прошлая приёмка RAG и Windows](RAG_EVALUATION.md), [исходный прогон](RAG_RESULTS.md) и [независимый аудит](BENCHMARK_AUDIT.md).
- [Проектные критерии](https://docs.google.com/presentation/d/1eLCNqii4sCtwjf64vnpehFnbAkJB2MW5pSVeBi_4NA8/edit) и [командные материалы](https://drive.google.com/drive/folders/1AvlZ-0ziMJs9QCan8BE9WH24QuGyELSA).
