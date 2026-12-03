# Tian Shan Trail Assistant

Локальный учебный помощник для походов в Кыргызстане. В чате можно искать сведения о маршрутах, снаряжении, погоде, разрешениях и высоте. Форма восхождения оценивает достижение вершины по данным исторических гималайских экспедиций.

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

1. Установите [LM Studio для Windows](https://lmstudio.ai/download). В Discover загрузите [Qwen2.5-1.5B-Instruct Q4_K_M](https://huggingface.co/lmstudio-community/Qwen2.5-1.5B-Instruct-GGUF) и [multilingual-e5-small Q8_0 от janusz-bit](https://huggingface.co/janusz-bit/multilingual-e5-small-gguf). В Developer загрузите обе модели и запустите Local Server на порту 1234 с выключенным Serve on Local Network.
2. При загрузке задайте контекст Qwen 8192 и E5 512. Получите идентификаторы через `(Invoke-RestMethod http://127.0.0.1:1234/v1/models).data.id`. Скопируйте идентификаторы загруженных моделей полностью и задайте их в терминале перед запуском приложения:

   ```powershell
   $env:LM_STUDIO_CHAT_MODEL = "<ID chat-модели>"
   $env:LM_STUDIO_EMBED_MODEL = "<ID embedding-модели>"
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

Воспроизводимый сценарий для защиты. Рассчитайте профиль 8000 м, весна, 35 лет, M, восходитель, с кислородом. Ожидаемая оценка — около 54,8%, при выключенном кислороде — около 20,7%. Нажмите «Спросить об акклиматизации». При доступном корпусе и LM Studio ответ должен содержать сохранённую оценку, пояснение по акклиматизации, фрагмент и ссылку. Для отдельного поиска введите, например, «Что взять для похода на 3800 м?».

У модели диапазон высоты 5407–8850 м и возраста 15–80 лет. Используйте сравнение входов как объяснение чувствительности модели. Для планирования реального восхождения важны местные условия и опыт команды.

- [Описание для клиента](CLIENT.md), [инструкция Client Day](CLIENT_DAY.md) и [журнал](break_log.csv).
- [Сценарий защиты](DEFENSE.md) и [карточка данных](DATASET_CARD.md).
- [Протокол проверки на Windows](VERIFICATION.md) и [разбор 20 вопросов RAG](RAG_RESULTS.md).
- [Проектные критерии](https://docs.google.com/presentation/d/1eLCNqii4sCtwjf64vnpehFnbAkJB2MW5pSVeBi_4NA8/edit) и [командные материалы](https://drive.google.com/drive/folders/1AvlZ-0ziMJs9QCan8BE9WH24QuGyELSA).
