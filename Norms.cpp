#include <cmath>
#include <pthread.h>
#include "Norms.h"

struct DataNev
{
	double* A;
	double* b;
	double* x;
	double* norm_r;
	double* norm_b;
	int n;
	int thread_id;
	int num_threads;
	pthread_mutex_t* crit_sect;
};

struct DataEr
{
	double* x;
	double* norm_er;
	int n;
	int thread_id;
	int num_threads;
	pthread_mutex_t* crit_sect;
};

void* WorkerNev(void* arg)
{
	DataNev* data = static_cast<DataNev*>(arg);
	double* A = data->A;
	double* b = data->b;
	double* x = data->x;
	int n = data->n;
	int thread_id = data->thread_id;
	int total_threads = data->num_threads + 1;

	double local_norm_r = 0.0;
	double local_norm_b = 0.0;

	for (int i = thread_id; i < n; i += total_threads)
	{
		double Ax_i = 0.0;
		for (int j = 0; j < n; j++)
		{
			Ax_i += A[i * n + j] * x[j];
		}

		double r_i = Ax_i - b[i];
		local_norm_r += r_i * r_i;
		local_norm_b += b[i] * b[i];
	}

	pthread_mutex_lock(data->crit_sect);
	*(data->norm_r) += local_norm_r;
	*(data->norm_b) += local_norm_b;
	pthread_mutex_unlock(data->crit_sect);

	return nullptr;
}

void* WorkerEr(void* arg)
{
	DataEr* data = static_cast<DataEr*>(arg);
	double* x = data->x;
	int n = data->n;
	int thread_id = data->thread_id;
	int total_threads = data->num_threads + 1;

	double local_norm_er = 0.0;

	for (int i = thread_id; i < n; i += total_threads)
	{
		double exact = (i % 2 == 0) ? 1.0 : 0.0;
		double diff = x[i] - exact;
		local_norm_er += diff * diff;
	}

	pthread_mutex_lock(data->crit_sect);
	*(data->norm_er) += local_norm_er;
	pthread_mutex_unlock(data->crit_sect);

	return nullptr;
}

double CalcNormNev(double* A, double* b, double* x, int n, int num_threads)
{
	double norm_r = 0.0;
	double norm_b = 0.0;
	int total_threads = num_threads + 1;

	pthread_t* threads = new pthread_t[total_threads];
	pthread_mutex_t crit_sect;
	pthread_mutex_init(&crit_sect, nullptr);

	DataNev* arg = new DataNev[total_threads];
	for (int k = 0; k < total_threads; k++)
	{
		arg[k].A = A;
		arg[k].b = b;
		arg[k].x = x;
		arg[k].n = n;
		arg[k].norm_r = &norm_r;
		arg[k].norm_b = &norm_b;
		arg[k].thread_id = k;
		arg[k].num_threads = num_threads;
		arg[k].crit_sect = &crit_sect;
		pthread_create(&threads[k], nullptr, WorkerNev, &arg[k]);
	}

	for (int t = 0; t < total_threads; t++)
	{
		pthread_join(threads[t], nullptr);
	}

	pthread_mutex_destroy(&crit_sect);
	delete[] threads;
	delete[] arg;

	norm_r = std::sqrt(norm_r);
	norm_b = std::sqrt(norm_b);

	if (norm_b > 0.0)
	{
		return norm_r / norm_b;
	}
	return norm_r;
}

double CalcErNorm(double* x, int n, int num_threads)
{
	double norm_er = 0.0;
	int total_threads = num_threads + 1;

	pthread_t* threads = new pthread_t[total_threads];
	pthread_mutex_t crit_sect;
	pthread_mutex_init(&crit_sect, nullptr);

	DataEr* arg = new DataEr[total_threads];
	for (int k = 0; k < total_threads; k++)
	{
		arg[k].x = x;
		arg[k].n = n;
		arg[k].norm_er = &norm_er;
		arg[k].thread_id = k;
		arg[k].num_threads = num_threads;
		arg[k].crit_sect = &crit_sect;
		pthread_create(&threads[k], nullptr, WorkerEr, &arg[k]);
	}

	for (int t = 0; t < total_threads; t++)
	{
		pthread_join(threads[t], nullptr);
	}

	pthread_mutex_destroy(&crit_sect);
	delete[] threads;
	delete[] arg;

	return std::sqrt(norm_er);
}