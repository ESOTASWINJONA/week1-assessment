#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os


# In[2]:


employees = pd.read_csv("../data/employees.csv")

employees


# In[3]:


print("Dataset Information:")

employees.info()

print("\nStatistical Description:")

display(employees.describe())

print("\nFirst Five Records:")

display(employees.head())


# In[4]:


print("Missing Values:")

print(employees.isnull().sum())

print("\nDuplicate Rows:")

print(employees.duplicated().sum())


# In[5]:


employees["salary"] = pd.to_numeric(
    employees["salary"],
    errors="coerce"
)

employees["salary"] = employees["salary"].fillna(
    employees["salary"].median()
)

employees = employees.drop_duplicates()

employees["id"] = employees["id"].astype(int)

employees


# In[6]:


department_summary = employees.groupby("department").agg(
    headcount=("id", "count"),
    average_salary=("salary", "mean"),
    maximum_salary=("salary", "max"),
    minimum_salary=("salary", "min")
)

department_summary


# In[7]:


city_summary = employees.groupby("city").agg(
    employee_count=("id", "count"),
    average_salary=("salary", "mean")
)

city_summary


# In[8]:


highest_paid = employees.sort_values(
    by="salary",
    ascending=False
)

highest_paid[["name", "department", "salary"]]


# In[9]:


get_ipython().run_line_magic('timeit', 'employees["salary"].mean()')


# In[10]:


os.makedirs("../reports", exist_ok=True)


# In[11]:


average_salary = employees.groupby("department")["salary"].mean()

plt.figure(figsize=(8, 5))

average_salary.plot(kind="bar", label="Average Salary")

plt.title("Average Salary by Department")
plt.xlabel("Department")
plt.ylabel("Average Salary")
plt.legend()
plt.tight_layout()

plt.savefig("../reports/department_salary.png")

plt.show()


# In[12]:


plt.figure(figsize=(8, 5))

plt.hist(employees["salary"], bins=5, label="Employee Salary")

plt.title("Employee Salary Distribution")
plt.xlabel("Salary")
plt.ylabel("Number of Employees")
plt.legend()
plt.tight_layout()

plt.savefig("../reports/salary_distribution.png")

plt.show()


# In[13]:


plt.figure(figsize=(8, 5))

plt.scatter(
    employees["id"],
    employees["salary"],
    label="Employee Salary"
)

plt.title("Employee ID vs Salary")
plt.xlabel("Employee ID")
plt.ylabel("Salary")
plt.legend()
plt.tight_layout()

plt.savefig("../reports/employee_salary_scatter.png")

plt.show()


# In[14]:


plt.figure(figsize=(8, 5))

average_salary.plot(
    kind="line",
    marker="o",
    label="Average Salary"
)

plt.title("Department Salary Comparison")
plt.xlabel("Department")
plt.ylabel("Average Salary")
plt.legend()
plt.tight_layout()

plt.savefig("../reports/department_salary_line.png")

plt.show()

