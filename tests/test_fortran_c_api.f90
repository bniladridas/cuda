program test_fortran_c_api
  use, intrinsic :: iso_c_binding
  use cuda_kernels_c_api
  implicit none
  integer(c_int32_t), parameter :: status_success = 0_c_int32_t
  integer(c_int32_t), parameter :: status_invalid_argument = 1_c_int32_t
  integer(c_int32_t) :: status
  real(c_float), target :: input(4), scratch(4096), output(1)
  integer(c_int64_t) :: scratch_elements

  input = 1.0_c_float
  scratch = 0.0_c_float
  output = 0.0_c_float

  status = vecadd_f32(c_null_ptr, c_null_ptr, c_null_ptr, 0_c_int64_t, c_null_ptr)
  if (status /= status_success) error stop "zero-length vecadd failed"

  status = vecadd_f32(c_loc(input(1)), c_loc(input(1)), c_loc(output(1)), &
                      4_c_int64_t, c_null_ptr)
  if (status /= status_success) error stop "valid vecadd binding failed"

  status = vecadd_f32(c_null_ptr, c_null_ptr, c_null_ptr, -1_c_int64_t, c_null_ptr)
  if (status /= status_invalid_argument) error stop "negative vecadd length accepted"

  status = reduce_f32(c_null_ptr, c_null_ptr, c_null_ptr, 0_c_int64_t, &
                      0_c_int64_t, c_null_ptr)
  if (status /= status_invalid_argument) error stop "null reduction output accepted"

  status = reduce_f32(c_null_ptr, c_loc(output(1)), c_loc(scratch(1)), &
                      4_c_int64_t, 4096_c_int64_t, c_null_ptr)
  if (status /= status_invalid_argument) error stop "null reduction input accepted"

  status = reduce_f32(c_loc(input(1)), c_loc(output(1)), c_loc(scratch(1)), &
                      4_c_int64_t, 4096_c_int64_t, c_null_ptr)
  if (status /= status_success) error stop "valid reduction binding failed"

  status = reduce_f32(c_loc(input(1)), c_loc(output(1)), c_loc(scratch(1)), &
                      4_c_int64_t, -1_c_int64_t, c_null_ptr)
  if (status /= status_invalid_argument) error stop "negative scratch size accepted"

  scratch_elements = reduce_scratch_elems(1_c_int64_t)
  if (scratch_elements /= 4096_c_int64_t) error stop "scratch size mismatch"
  scratch_elements = reduce_scratch_elems(-1_c_int64_t)
  if (scratch_elements /= -1_c_int64_t) error stop "negative scratch query mismatch"
  print *, "OK [fortran_c_api] ISO_C_BINDING compile/link and validation passed"
end program test_fortran_c_api
