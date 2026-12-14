# Career Paths Map from Job Postings

| Name              | LinkedIn URL                                      |                                                            
|-------------------|---------------------------------------------------|
| Gabriel Chambers  | www.linkedin.com/in/gabriel-chambers-005gc/       |                                                                          
| Ngoc Tran         | www.linkedin.com/in/ngoc-tran-profile/            |                                                                          
| Pedrocia De-Sosoo | www.linkedin.com/in/pedrocia-de-sosoo-9236512ab/  |                                                                          
| Robert Johnson    | www.linkedin.com/in/rjohnsoncs                    |                                                                          
| Sarah Yang        | www.linkedin.com/in/sarah-yang-sy/                |                                                                          

---

## 🎯 **Project Highlights**

- Developed a machine learning model using kNN to build a job search tool that creatively visualizes the career search process
- Generated potential career mappings through similar vector embeddings representing individual job postings
- Created 3D model of career mappings using UMAP
- Sponsored by Candogram

---

## 👩🏽‍💻 **Setup and Installation**

**1. Clone the repository**
```bash
git clone https://github.com/<your-org-or-username>/<repo-name>.git
cd <repo-name>
```

**2. Set up the environment** (Python 3.10–3.12)
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Get the dataset**
Download the CSV from [NYC Open Data: Jobs NYC Postings](https://data.cityofnewyork.us/d/kpav-sd4t) (Export → CSV) and save it as `data/Jobs_NYC_Postings_20260608.csv`.

**5. Run the scripts** (from the `notebooks/` folder)
```bash
python data_cleaning.py   # clean descriptions
python embedding.py       # generate embeddings
python UMAP.py            # first run caches UMAP coordinates; Ctrl+C once it starts the server
python edges.py           # build career-level connections
python UMAP.py            # launch the app at http://127.0.0.1:8050

---

## 🏗️ **Project Overview**

This project is an AI Studio challenge project in partnership with **Candogram** and Break Through Tech.

The job market is abstract. There are millions of job postings each one for a single job. The job descriptions comprise much of the work people do in companies. This includes different levels of seniority and experience. Work tasks build from entry level to senior and
executive.

The project results in a UMAP visualization showing clustered jobs at different levels of experience. Jobs that are related to each other but on different levels of experience are connect with a line allowing a student to explore career paths. It gives users an interactive way to compare similar and progressing roles across different experience levels and make informed decisions about their intended career.

---

## 📊 **Data Exploration**

**You might consider describing the following (as applicable):**

Dataset: NYC Open Jobs Dataset (September 2025)
Preprocessing: Removing outliers, removing duplicates, reducing noise in job descriptions, etc.
Challenges: Duplicates persisting after initial functions, removing potentially relevant information through "reducing noise"

---

## 🧠 **Model Development**

Our model has three steps:

First, our embedding model turns each cleaned job description into a 384-number embedding, so jobs that describe similar work land close together. Second, UMAP, which we use twice. We first compress the embeddings to 50 dimensions so nearest neighbor distances are more meaningful. Then we compress again to 2D for the map, and career level becomes the height, which gives us the 3D view. The tradeoff is that squeezing down to 2D loses information. Third, kNN. We group jobs by career level, from Student to Executive, and connect each job to its three most similar jobs one level above it (using the 50d embeddings). Those links are the career paths.

---

## 📈 **Results & Key Findings**

**You might consider describing the following (as applicable):**

Because we used unsupervised learning, we don't have a ground truth for what a correct career path looks like. Our paths look reasonable to us, but that's not a measurement. For future iterations, we'd use user feedback as the evaluation. Job seekers and career coaches could rate whether a suggested next step is realistic, and we could track which recommendations people actually click and follow. That gives us numbers, and lets us make corrections to the model, such as the number of neighbors or the embedding model, based on what users find useful.

---

## 🚀 **Next Steps**

* Test the website with real job seekers (via surveys or another feedback evaluation method) to assess the success of our job search tool
* Limited to New York Job Postings -> Include open job postings nationwide
* Add filters for salary, agency and location

---

## 📝 **License**

Our project is not licensed yet. Check back at another time or contact us to check the status of licensing.

---

## 🙏 **Acknowledgements** (Optional but encouraged)

Thank you to Henning Seip (Challenge Advisor and Founder of Candogram), Nagalakshmi Pulivarthi (AI Studio Coach), Break Through Tech AI, and our fellow team members!

---

## 🌐 **Website (JavaScript)**

The interactive map lives in `web/` as a static site: `index.html`, `styles.css` and `app.js`, using Plotly.js. It's a JavaScript version of `notebooks/UMAP.py`.

**Run it locally**
```bash
cd web
python3 -m http.server 8000   # then open http://localhost:8000
```
(Opening `index.html` directly won't work, because the browser blocks loading the JSON data from a file.)

**Update the data** after re-running the pipeline (`data_cleaning.py` → `embedding.py` → `UMAP.py` → `edges.py`):
```bash
python scripts/export_web_data.py   # rewrites web/data/career_map.json
```

**Deploy on Vercel:** import the repo, set **Root Directory** to `web` and **Framework Preset** to *Other*, then leave the build command empty. Every push to `main` redeploys.
