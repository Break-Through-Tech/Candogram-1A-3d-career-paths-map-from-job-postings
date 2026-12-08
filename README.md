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

- Developed a machine learning model using `[model type/technique]` to address `[challenge project task]`.
- Achieved `[key metric or result]`, demonstrating `[value or impact]` for `[host company]`.
- Generated actionable insights to inform business decisions at `[host company or stakeholders]`.
- Implemented `[specific methodology]` to address industry constraints or expectations.

---

## 👩🏽‍💻 **Setup and Installation**

**Provide step-by-step instructions so someone else can run your code and reproduce your results. Depending on your setup, include:**

* How to clone the repository
* How to install dependencies
* How to set up the environment
* How to access the dataset(s)
* How to run the notebook or scripts

---

## 🏗️ **Project Overview**

**Describe:**

This project is an AI Studio challenge project in partnership with **Candogram** and Break Through Tech.

The job market is abstract. There are millions of job postings each one for a single job. The job descriptions comprise much of the work people do in companies. This includes different levels of seniority and experience. Work tasks build from entry level to senior and
executive.

The project results in a UMAP visualization showing clustered jobs at different levels of experience. Jobs that are related to each other but on different levels of experience are connect with a line allowing a student to explore career paths. It gives users an interactive way to compare similar and progressing roles across different experience levels and make informed decisions about their intended career.

---

## 📊 **Data Exploration**

**You might consider describing the following (as applicable):**

* The dataset(s) used: origin, format, size, type of data
* Data exploration and preprocessing approaches
* Insights from your Exploratory Data Analysis (EDA)
* Challenges and assumptions when working with the dataset(s)

---

## 🧠 **Model Development**

**You might consider describing the following (as applicable):**

* Model(s) used (e.g., CNN with transfer learning, regression models)
* Feature selection and Hyperparameter tuning strategies
* Training setup (e.g., % of data for training/validation, evaluation metric, baseline performance)


---

## 📈 **Results & Key Findings**

**You might consider describing the following (as applicable):**

* Performance metrics (e.g., Accuracy, F1 score, RMSE)
* How your model performed
* Insights from evaluating model fairness

**Potential visualizations to include:**

* Confusion matrix, precision-recall curve, feature importance plot, prediction distribution, outputs from fairness or explainability tools

---

## 🚀 **Next Steps**

* Limited to New York Job Postings -> Include open job postings nationwide

---

## 📝 **License**

Specify how your project can be used by others. Choose an appropriate license and link it here (e.g., MIT, Apache 2.0). Make sure your Challenge Advisor approves of the selected license type. 

**Example:**
This project is licensed under the MIT License.

---

## 📄 **References** (Optional but encouraged)

Cite relevant papers, articles, or resources that supported your project.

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
