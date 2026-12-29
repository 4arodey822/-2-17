#include <iostream>
#include <cmath>
#include <utility>
#include <pthread.h>
#include "Solve.h"

struct Data
{
	double* A;
	double* b;
	int n;
	int* Index1;
	int* Index2;
	int* Shift;
	int thread_id;
	int num_threads;
	int* status;
	pthread_barrier_t* barrier;
};

void ProcessStep(Data* data)
{
	double* A = data->A;
	double* b = data->b;
	int n = data->n;
	int* Index1 = data->Index1;
	int* Index2 = data->Index2;
	int* Shift = data->Shift;
	int thread_id = data->thread_id;
	int num_threads = data->num_threads;
	int total_threads = num_threads + 1;
	pthread_barrier_t* barrier = data->barrier;

	for (int i = 0; i < n; i++)
	{
		
		if (i + thread_id < n)
		{
			Index1[thread_id] = i + thread_id;
			Index2[thread_id] = i;
			double Max = std::fabs(A[Index1[thread_id] * n + i]);

			for (int s = i + thread_id; s < n; s += total_threads)
			{
				for (int k = i; k < n; k++)
				{
					double val = std::fabs(A[s * n + k]);
					if (Max < val)
					{
						Max = val;
						Index1[thread_id] = s;
						Index2[thread_id] = k;
					}
				}
			}
		}

		pthread_barrier_wait(barrier);

		if (thread_id == num_threads)
		{
			if (i + num_threads >= n)
			{
				Index1[num_threads] = Index1[0];
				Index2[num_threads] = Index2[0];
			}

			double global_max = std::fabs(A[Index1[num_threads] * n + Index2[num_threads]]);
			for (int l = 0; (l < num_threads) && (l < (n - i)); l++)
			{
				double cand = std::fabs(A[Index1[l] * n + Index2[l]]);
				if (global_max < cand)
				{
					global_max = cand;
					Index1[num_threads] = Index1[l];
					Index2[num_threads] = Index2[l];
				}
			}

			if (global_max < 1e-30)
			{
				*(data->status) = 1;
			}
		}

		pthread_barrier_wait(barrier);

		if (*(data->status) != 0)
		{
			return;
		}

		int max_col = Index2[num_threads];
		if (max_col != i)
		{
			for (int s = thread_id; s < n; s += total_threads)
			{
				std::swap(A[s * n + i], A[s * n + max_col]);
			}
		}

		if (thread_id == num_threads)
		{
			std::swap(Shift[i], Shift[max_col]);
		}

		pthread_barrier_wait(barrier);

		int max_row = Index1[num_threads];
		double pivot = A[max_row * n + i];

		for (int k = i + 1 + thread_id; k < n; k += total_threads)
		{
			if (max_row != i)
			{
				std::swap(A[i * n + k], A[max_row * n + k]);
			}
			A[i * n + k] /= pivot;
		}

		pthread_barrier_wait(barrier);

		if (thread_id == num_threads)
		{
			if (max_row != i)
			{
				std::swap(A[i * n + i], A[max_row * n + i]);
				std::swap(b[i], b[max_row]);
			}
			b[i] /= A[i * n + i];
			A[i * n + i] = 1.0;
		}

		pthread_barrier_wait(barrier);

		for (int s = thread_id; s < n; s += total_threads)
		{
			if (s != i)
			{
				double factor = A[s * n + i];
				for (int k = i + 1; k < n; k++)
				{
					A[s * n + k] -= A[i * n + k] * factor;
				}
				b[s] -= b[i] * factor;
				A[s * n + i] = 0.0;
			}
		}

		pthread_barrier_wait(barrier);
	}
}

void* Worker(void* arg)
{
	Data* data = static_cast<Data*>(arg);
	ProcessStep(data);
	return nullptr;
}

int Solve(double* A, const int n, double* b, double* x, const int num_threads)
{
	if (n <= 0 || num_threads < 0)
	{
		return 1;
	}

	pthread_barrier_t barrier;
	pthread_barrier_init(&barrier, nullptr, num_threads + 1);

	int* Index1 = new int[num_threads + 1];
	int* Index2 = new int[num_threads + 1];
	int* Shift = new int[n];
	int status = 0;

	for (int i = 0; i < n; i++)
	{
		Shift[i] = i;
	}

	pthread_t* threads = new pthread_t[num_threads];
	Data* arg = new Data[num_threads + 1];

	for (int k = 0; k <= num_threads; k++)
	{
		arg[k].A = A;
		arg[k].b = b;
		arg[k].n = n;
		arg[k].Index1 = Index1;
		arg[k].Index2 = Index2;
		arg[k].Shift = Shift;
		arg[k].thread_id = k;
		arg[k].num_threads = num_threads;
		arg[k].status = &status;
		arg[k].barrier = &barrier;
	}

	for (int thread_id = 0; thread_id < num_threads; thread_id++)
	{
		pthread_create(&threads[thread_id], nullptr, Worker, &arg[thread_id]);
	}

	ProcessStep(&arg[num_threads]);

	for (int t = 0; t < num_threads; t++)
	{
		pthread_join(threads[t], nullptr);
	}

	if (status == 0)
	{
		for (int i = 0; i < n; i++)
		{
			x[Shift[i]] = b[i];
		}
	}

	pthread_barrier_destroy(&barrier);
	delete[] threads;
	delete[] arg;
	delete[] Index1;
	delete[] Index2;
	delete[] Shift;

	return status;
}