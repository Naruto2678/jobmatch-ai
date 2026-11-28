"""Generates data/sample_jobs.csv: SYNTHETIC postings for smoke-testing only (random companies, templated text).
For a real demo, download a real jobs dataset (see README) and ingest that instead."""
import csv
import random

random.seed(7)
CITIES = ["Gurugram", "Bengaluru", "Pune", "Hyderabad", "Mumbai", "Noida", "Remote", "Remote", "Chennai"]
TYPES = ["Full-time", "Internship", "Contract"]
COMPANIES = ["Northwind Labs", "Bluepeak Systems", "Kiteworks AI", "Orbit Logic", "Pixelforge", "Zenith Cloud",
             "Lumen Analytics", "Ardent Tech", "Cobalt Works", "Helix Data", "Quanta Retail", "Vertex Payments"]
LEVELS = ["", "Junior ", "Senior ", "Associate ", "Lead "]
ROLES = {
 "Backend Engineer": (["Python", "FastAPI", "Django", "PostgreSQL", "REST APIs", "Redis", "Docker"],
   ["Design and maintain server-side services that power our product.", "Write clean Python code and expose well-documented REST endpoints.",
    "Optimise database queries and keep latency low under heavy traffic.", "Own services end to end, from design to on-call."]),
 "Machine Learning Engineer": (["Python", "PyTorch", "scikit-learn", "MLOps", "NLP", "TensorFlow", "Docker"],
   ["Train, evaluate and deploy models that learn from large datasets.", "Turn research prototypes into reliable production inference services.",
    "Monitor model drift and retrain pipelines as data changes.", "Work with LLMs, embeddings and retrieval to ship intelligent features."]),
 "Data Scientist": (["Python", "Pandas", "Statistics", "SQL", "Machine Learning", "A/B testing"],
   ["Explore messy data to find patterns that drive business decisions.", "Build predictive models and explain their results to stakeholders.",
    "Design experiments and measure their impact with statistics.", "Communicate findings through clear notebooks and presentations."]),
 "Data Analyst": (["SQL", "Excel", "Power BI", "Tableau", "Python", "Dashboards"],
   ["Turn raw business data into dashboards and weekly reports.", "Write SQL queries to answer questions from sales and operations teams.",
    "Clean and validate datasets before analysis.", "Track KPIs and highlight trends for leadership."]),
 "Data Engineer": (["Python", "SQL", "Airflow", "Spark", "ETL", "BigQuery", "Kafka"],
   ["Build pipelines that move data from many sources into a central warehouse.", "Schedule and monitor batch and streaming jobs.",
    "Model warehouse tables so analysts can query them quickly.", "Ensure data quality with automated checks."]),
 "DevOps Engineer": (["Kubernetes", "Docker", "AWS", "Terraform", "CI/CD", "Linux", "Monitoring"],
   ["Keep servers and deployment pipelines reliable and automated.", "Manage cloud infrastructure as code.",
    "Set up alerting and respond to production incidents.", "Speed up releases by improving build and deploy tooling."]),
 "Frontend Engineer": (["React", "TypeScript", "JavaScript", "CSS", "HTML", "Redux"],
   ["Build responsive user-facing web pages with React.", "Turn designs into accessible, fast interfaces.",
    "Consume backend APIs and handle state cleanly.", "Write component tests and keep the UI polished."]),
 "Full Stack Developer": (["React", "Node.js", "TypeScript", "PostgreSQL", "REST APIs", "Docker"],
   ["Ship features across the web interface and the server.", "Own small products from idea to deployment.",
    "Connect front-end screens to backend services and databases.", "Collaborate closely with design and product."]),
 "Android Developer": (["Kotlin", "Android SDK", "Jetpack Compose", "Flutter", "REST APIs"],
   ["Create mobile apps for Android phones used by millions.", "Implement smooth screens and offline support.",
    "Profile and fix performance issues on low-end devices.", "Publish and maintain releases on the Play Store."]),
 "QA Automation Engineer": (["Selenium", "Pytest", "Test automation", "CI/CD", "Python", "API testing"],
   ["Test software automatically before every release.", "Write automated suites that catch regressions early.",
    "Report defects clearly and verify fixes.", "Improve test coverage across web and API layers."]),
 "Security Analyst": (["SIEM", "Network security", "Incident response", "Python", "Vulnerability scanning"],
   ["Protect company systems from cyber threats and monitor alerts.", "Investigate suspicious activity and run incident response.",
    "Scan for vulnerabilities and coordinate fixes.", "Write security policies and train staff."]),
 "Product Manager": (["Roadmapping", "User research", "Analytics", "Agile", "Stakeholder management"],
   ["Own the product roadmap and prioritise what the team builds next.", "Talk to customers to understand their problems.",
    "Write clear requirements and work with engineers and designers.", "Measure feature success with data."]),
 "UI/UX Designer": (["Figma", "Prototyping", "User research", "Wireframing", "Design systems"],
   ["Design intuitive screens and interactive prototypes.", "Run usability tests and iterate on feedback.",
    "Maintain a consistent design system across products.", "Partner with engineers to bring designs to life."]),
 "Technical Recruiter": (["Sourcing", "Interviewing", "ATS", "Employer branding", "Communication"],
   ["Hire and onboard new employees across engineering teams.", "Source candidates and screen them for fit.",
    "Coordinate interviews and keep candidates informed.", "Build talent pipelines for hard-to-fill roles."]),
 "Sales Executive": (["CRM", "Negotiation", "Cold outreach", "SaaS", "Presentations"],
   ["Sell software to enterprise clients and close deals.", "Generate leads and run product demos.",
    "Maintain accounts and grow revenue from existing customers.", "Report pipeline status to the sales head."]),
}
GENERIC = ["We are a fast-growing company with a collaborative culture.", "You will work with a friendly, cross-functional team.",
           "Strong communication skills and curiosity are important.", "We offer flexible hours and learning budgets.",
           "Freshers and early-career candidates are welcome to apply."]
rows = []
for n in range(420):
    role = random.choice(list(ROLES))
    skills, duties = ROLES[role]
    lvl = random.choice(LEVELS)
    typ = random.choice(TYPES)
    title = f"{lvl}{role}" + (" Intern" if typ == "Internship" else "")
    desc = " ".join(random.sample(duties, 3) + random.sample(GENERIC, 2))
    rows.append({"title": title, "company_name": random.choice(COMPANIES), "location": random.choice(CITIES),
                 "work_type": typ, "skills": ", ".join(random.sample(skills, min(4, len(skills)))),
                 "description": desc, "url": f"https://example.com/jobs/{n}"})
with open("data/sample_jobs.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("wrote data/sample_jobs.csv", len(rows), "rows")
