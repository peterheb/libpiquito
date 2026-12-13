/* The environment variables the library reads for itself, in one table
 * (env.c): what each takes, in one spelling. One that holds anything else
 * is refused by pk_model_load, so that a switch misspelt is not a run
 * believed switched. AGENT_NOTES.md, "Environment variables". */
#ifndef PK_ENV_H
#define PK_ENV_H

#include <stddef.h>

/* The number a variable of the table holds; `unset` where it is not set,
 * is empty, or holds what the table does not take */
int pk_env_int(const char *name, int unset);

/* 1 where a switch of the table is "1" */
int pk_env_on(const char *name);

/* 0, or -1 with the first variable of the table whose value it does not
 * take, and what it takes, in why */
int pk_env_problem(char *why, size_t whylen);

#endif
