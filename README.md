# Our proposed model

A recommendation model for Amazon products. It predicts how many stars a user gives to a product, and it recommends 20 products to every user. It uses the reviews (text, stars, time, helpfulness, quality), the reputation of the users, the product images and the product categories. Three Transformers work one after another: **Category-aware**, **Quality-aware** and **Hop-aware**.

You start one file. The program downloads the dataset, prepares it, finds the best values, trains and tests all models and makes the tables and figures.

```
our-model/
├── run.bat            starts everything on Windows
├── run.sh             starts everything on Linux
├── config.py          all settings. The only file that you change
├── main.py            runs the steps in the correct order
├── steps/             step 1 to step 9 (data, dataset package, rings, training, results)
├── model/             the model itself (data, three Transformers, network, training, measurement)
├── tools/             two small helpers for other datasets (see part 7)
├── notebook.ipynb     the same program as one notebook
└── requirements.txt   the needed libraries
```

## 1. Step by step

1. Install **Python 3.11 or newer** from https://www.python.org/downloads/. On Windows, tick **Add python.exe to PATH**.
2. Download this repository: green button **Code → Download ZIP**. Unzip it. (With git: `git clone` and the address behind the button **Code**.)
3. Open a terminal in the folder where you see `README.md` and `config.py`. In VS Code: **File → Open Folder**, then **Terminal → New Terminal**.
4. Start the short test. It runs the whole program with a very small dataset.

   Windows:
   ```powershell
   .\run.bat --test
   ```
   Linux:
   ```bash
   bash run.sh --test
   ```
   The first start makes the folder `.venv` and installs all libraries, also the PyTorch version that fits your graphics card.
5. Wait for the line `THE TEST IS FINISHED`. If you see `STOP`, look at part 10. The numbers of this test have no meaning.
6. Choose your dataset in `config.py`, for example `DATASET = "baby"`. For other datasets, see part 7. For the other settings, see part 5.
7. Start the complete program. It runs for many hours. On a server, read part 6 first.

   Windows:
   ```powershell
   .\run.bat
   ```
   Linux:
   ```bash
   bash run.sh
   ```
8. Open `output/results/results.html`. It shows all tables and figures.

If the program stops for any reason, start the same command again. It continues where it stopped.

## 2. What the computer needs

| Part | Needed |
|---|---|
| System | Linux (recommended) or Windows 10/11, Python 3.11 to 3.14 |
| Graphics card | NVIDIA with a new driver. 16 GB memory for the start values, 24 GB or more for large values (embedding size 512 or 1024, ring depth 8 or 9). With 8 GB, the program calculates in smaller parts, which is much slower |
| Main memory | about 32 GB for Baby Products |
| Disk | about 50 GB free per dataset |
| Internet | yes: the dataset, the product images and the ready language and image models are downloaded |

If the memory of the graphics card is too small for one value, the program calculates in smaller parts. If this is also not enough, the table shows "not enough memory" and the other trainings continue.

`python main.py --check` shows the plan and the computer. It starts nothing.

## 3. The three methods

The model gives two numbers for every user and product: the **suitability** (how well does the product suit the user?) and the **predicted rating** (1 to 5 stars). There are three methods to learn and to make the top 20 list:

| Method | What it learns | The top 20 list is sorted by | Its own measure on the validation reviews |
|---|---|---|---|
| **Rating** | the stars (squared error) | predicted rating | smallest RMSE |
| **Ranking** | which products suit the user (ranking loss), and the stars | suitability | highest R@20 |
| **Combined** | both together: the ranking loss uses suitability × predicted rating | suitability × predicted rating | highest R@20 |

**The comparison is fair, because nothing is shared:** every method has its own training, its own best values, its own best epoch and its own top 20 list. At the end, all three are in one table.

**The final method** is the one with the highest R@20 of the validation reviews. If the difference between this method and Combined is not larger than chance, Combined is taken.

## 4. What the program does

| Step | File | What happens |
|---|---|---|
| 1 | `step1_reviews.py` | downloads and cleans the reviews. Every user and every product has at least 5 reviews. The newest review of every user is the test. Two thirds of the other reviews are for training, one third is for validation (by time) |
| 2 | `step2_images.py` | downloads the product images and makes one image vector per product |
| 3 | `step3_texts.py` | makes the text vectors of the products and reviews, and the helpfulness of every review |
| 4 | `step4_dataset_zip.py` | makes the dataset package: the same data for every model |
| 5 | `step5_reputation.py` | calculates the reputation of the users |
| 6 | `step6_quality.py` | calculates the quality of the reviews |
| 7 | `step7_rings.py` | makes the graph and the rings around every user and product |
| 8 | `step8_training.py` | all trainings, see below |
| 9 | `step9_results.py` | makes all tables and figures |

**The order of the trainings in step 8:**

- **Part A: find the best values.** Every method is trained with the start values. Then the other values of `config.py` are tested, and only one setting is changed at a time.
- **Part B: the full model.** All best values of the method are used together. If this is not better than the best single training, the values of the best single training are used.
- **Part C: without one Transformer.** The best model of every method is trained again without the Category-aware, the Quality-aware or the Hop-aware Transformer. So we see how much each of them helps.
- **Part D: compare the three methods.**

**Which reviews are used for what?**

- **Training reviews:** the model learns only from them. Helpfulness, quality, reputation and the rings are also made only from them. This is the same in the test.
- **Validation reviews:** only for the choice of the best values and the best epoch. The model never learns from them and never sees them.
- **Test reviews:** only for the results in the tables. They never decide anything.
- Products that a user already has (training or validation) are not in his test list, because he does not need them again.

## 5. The settings (config.py)

One value: the model runs with this value. Many values with commas: the first one is the **start value**, and all of them are tested.

```python
EMBEDDING_SIZE = 64, 128, 256, 512, 1024
BATCH_SIZE     = 2048, 128, 256, 512, 1024
RING_DEPTH     = 3, 5, 6, 8, 9
EPOCHS         = 1, 5, 10, 15, 20, 25, 30, 40, 50
WITHOUT        = "category", "quality", "hop"
METHODS        = "rating", "ranking", "combined"
```

- `EPOCHS`: the largest number is the limit. One training per method goes on to this limit and shows the result after each of these epochs. All other trainings stop after 5 epochs without a better validation result.
- `SEED = 42, 43, 44`: the best model of every method is trained with other random numbers, too. The table shows the average and the spread.
- For a shorter run, write only one value for a setting, for example `RING_DEPTH = 3`.
- `MAX_HOURS`: the program stops after this time. Start it again and it continues.

## 6. On a server

The program runs for many hours. Start it so that it continues when you close your computer:

```bash
tmux new -s model            # opens a window that stays alive on the server
bash run.sh
                             # leave the window: press Ctrl+B, then D
tmux attach -t model         # come back later
```

Without tmux: `nohup bash run.sh > run.txt 2>&1 &` and later `tail -f run.txt`.

To use only some graphics cards: `CUDA_VISIBLE_DEVICES=0,1 bash run.sh`. With several cards, one training runs on every card at the same time.

**With VS Code:** install the extension **Remote - SSH**, press `F1`, choose **Remote-SSH: Connect to Host** and write `name@address-of-the-server`. Then **File → Open Folder** → `our-model`, and **Terminal → New Terminal**. To see the results, right click on `output/results/results.html` → **Download**.

**On your own Windows computer:** switch off the sleep mode (**Settings → System → Power → Never**). A sleeping computer stops the training.

## 7. Another dataset

You never change the program code for another dataset. Find your case:

| Your dataset | What to do |
|---|---|
| **A.** A category of [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) with up to about 1.5 million reviews | Change one line |
| **B.** A very large category of Amazon Reviews 2023, for example Home and Kitchen or Electronics | One command, then change one line |
| **C.** Your own dataset, or a dataset of another website | Write your column names, one command, then change one line |

The number of reviews of every category is in [this table](https://amazon-reviews-2023.github.io/data_processing/5core.html) (column #Rating). If a category is larger and your graphics card has much memory, you can also try case A. The best values are found again for every dataset.

Run the short test of part 1 first, because it installs the libraries.

### Case A: a category of Amazon Reviews 2023

Write its exact name into `config.py` and start the program:

```python
DATASET = "Video_Games"
```

Many datasets one after another: `DATASET = "baby", "Video_Games", "Musical_Instruments"`. Very small categories, for example `Gift_Cards`, are only good for a test.

### Case B: a very large category

Home and Kitchen has 28.2 million reviews and Electronics has 15.5 million. This is too much for one normal graphics card. So make a smaller list first. It contains only the newest months, at most 1,250,000 reviews, and every user and product still has at least 5 reviews.

Windows:

```powershell
.venv\Scripts\python tools\smaller_dataset.py home
```

Linux:

```bash
.venv/bin/python tools/smaller_dataset.py home
```

Then write the name into `config.py` and start the program:

```python
DATASET = "home"
```

- For Electronics, write `electronics` in both places. For other categories, write the exact name, for example `Clothing_Shoes_and_Jewelry`.
- For another size, add the number: `tools/smaller_dataset.py home 500000`.
- The list is saved in the folder `input`, and the program uses it automatically. To use all reviews again, delete this list.
- If the program has already prepared this dataset with another size, delete its folder in `output` first, for example `output/home`.

### Case C: your own dataset

**1. Check your data.** You need two tables as CSV files. The names of the columns can be different.

| Table | Needed columns | Can be missing |
|---|---|---|
| Reviews, one row per review | user, product, stars (1, 2, 3, 4 or 5), review text, date | helpful votes |
| Products, one row per product | product, title, category, link to one image (`http...`) | description |

The model uses text and images, so a dataset without review texts or without images is not possible. At least 80% of the products need an image link. Users and products with fewer than 5 reviews are removed automatically.

**2. Copy your two tables** into the folder `input`. Make this folder if it is not there.

**3. Open `tools/own_dataset.py`** and change the lines between the two rulers. The left side stays as it is. On the right side, write the names of your files and columns:

```python
NAME = "My_Dataset"                       # begins with a capital letter, no spaces
REVIEW_FILE = "my_reviews.csv"            # one row = one review
PRODUCT_FILE = "my_products.csv"          # one row = one product

REVIEWS = {
    "user": "customer",
    "product": "product",
    "stars": "stars",
    "text": "comment",
    "date": "date",
    "helpful votes": None}
PRODUCTS = {
    "product": "product",
    "title": "name",
    "category": "group",
    "image link": "picture",
    "description": None}
```

`None` means: my data does not have this column.

**4. Start it.** It checks your data and makes three files in the folder `input`.

Windows:

```powershell
.venv\Scripts\python tools\own_dataset.py
```

Linux:

```bash
.venv/bin/python tools/own_dataset.py
```

**5. Write the same name into `config.py`** and start the program:

```python
DATASET = "My_Dataset"
```

**Is your data a little different?** Then change it before step 3. Save these lines as `change.py` in the main folder, keep only the lines that you need, and start it with `.venv\Scripts\python change.py` (Linux: `.venv/bin/python change.py`):

```python
import pandas

table = pandas.read_csv("input/my_reviews.csv")

# only if your file is a JSON file with one review per line
table = pandas.read_json("input/reviews.json", lines=True)

# only if your stars go from 1 to 10
table["stars"] = (table["stars"] / 2).round().clip(1, 5)

# only if you have many more reviews: keep the newest ones
table = table.sort_values("date").tail(1_250_000)

table.to_csv("input/my_reviews.csv", index=False)
```

Write dates as year-month-day, for example 2021-05-23. Seconds or milliseconds since 1970 are also possible.

### Only the dataset, for the training of other models

Set `ONLY_DATA = True` in `config.py` and start the program. For every dataset you get `output/<dataset>/data_package_<dataset>.zip`. It contains the reviews with the split, the image vectors, the text vectors, a file in the format of the toolbox MMRec, a small program that measures R@20, P@20 and NDCG@20, and a guide. If every model uses this file, the comparison is fair.

## 8. The results

| File in `output/results/` | Content |
|---|---|
| `results.html` | all tables and figures on one page |
| `tables/` | every table as CSV and as LaTeX |
| `figures/` | every figure as PNG and as PDF |
| `results_tables.tex` | all LaTeX tables in one file |
| `all_results.csv` | every training with all settings and results |
| `results.zip` | everything above, and the settings and logs of all trainings |

The tables: the three methods, the best values of every method, one table per setting (embedding size, batch size, ring depth, epochs), the model without one Transformer, groups of users and test products, the errors of the predicted rating compared with two simple guesses, the dataset, and the list of all trainings.

You can look at the results at any time. They are made again after every part of the training.

The complete top 20 lists of all users with the predicted ratings are in `output/<dataset>/top20_<method>.parquet`. Every training has its own folder in `output/<dataset>/runs`. `final.pt` is the finished model.

## 9. Stop, continue, and single steps

- Stop: `Ctrl+C`. Continue: start the same command again. Finished steps and finished trainings are not done again. A training that was stopped continues after its last epoch.
- One step only: `python main.py --step rings`. Again from the beginning: `python main.py --step rings --again`. The steps are `reviews`, `images`, `texts`, `zip`, `reputation`, `quality`, `rings`, `training` and `results`.
- For the commands with `python`, first type `source .venv/bin/activate` (Linux) or `.venv\Scripts\activate` (Windows).
- Files of another computer: copy its folder `output/<dataset>` to `input/<dataset>`.

## 10. Problems

| Message | What to do |
|---|---|
| `there is a mistake in the settings` | The message says which line of `config.py` is wrong |
| `NO GPU WAS FOUND` | The command `nvidia-smi` must show a graphics card. If it does, start `run.bat` or `run.sh` again |
| `no PyTorch version works with this graphics card` | Update the driver of the graphics card, or see https://pytorch.org/get-started/locally/ |
| Download error | Check the internet and start the same command again. It continues where it stopped |
| `No space left on device` | Free some disk space, or set `OUTPUT_FOLDER` in `config.py` to a larger disk |
| `not enough memory` in a table | This value needs a larger graphics card. All other results are correct |
| `the loss is not a number` in a table | The training does not work with this value (for example, a very large learning rate) |
| `error, see log.txt` in a table | The last lines of `output/<dataset>/runs/<name>/log.txt` show the reason. Start the program again to repeat only these trainings |
| `Python was not found` | Install Python (part 1, step 1), close the terminal, open a new one and start again |
| Linux: `ensurepip is not available` | `sudo apt install python3-venv`, delete the folder `.venv` and start again |
| `STOP: no reviews are left` | The dataset is too small. Users and products need at least 5 reviews |
| Windows: `running scripts is disabled` | `Set-ExecutionPolicy -Scope Process RemoteSigned`, then again |

## Source of the data

Amazon Reviews 2023: Y. Hou, J. Li, Z. He, A. Yan, X. Chen, J. McAuley. *Bridging Language and Items for Retrieval and Recommendation.* 2024. The data is not a part of this repository. The program downloads it from the website of the authors.
