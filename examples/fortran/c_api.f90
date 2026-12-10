module cuda_kernels_c_api
  use, intrinsic :: iso_c_binding
  implicit none
  private
  public :: vecadd_f32, reduce_f32, reduce_f64, reduce_scratch_elems

  interface
    function c_vecadd_f32(a, b, c, n, stream) bind(C, name="cuda_kernels_vecadd_f32") result(status)
      import :: c_ptr, c_int64_t, c_int32_t
      type(c_ptr), value :: a, b, c, stream
      integer(c_int64_t), value :: n
      integer(c_int32_t) :: status
    end function

    function c_reduce_f32(x, output, scratch, n, scratch_elements, stream) &
        bind(C, name="cuda_kernels_reduce_f32") result(status)
      import :: c_ptr, c_int64_t, c_int32_t
      type(c_ptr), value :: x, output, scratch, stream
      integer(c_int64_t), value :: n, scratch_elements
      integer(c_int32_t) :: status
    end function

    function c_reduce_f64(x, output, scratch, n, scratch_elements, stream) &
        bind(C, name="cuda_kernels_reduce_f64") result(status)
      import :: c_ptr, c_int64_t, c_int32_t
      type(c_ptr), value :: x, output, scratch, stream
      integer(c_int64_t), value :: n, scratch_elements
      integer(c_int32_t) :: status
    end function

    function c_reduce_scratch_elems(n) bind(C, name="cuda_kernels_reduce_scratch_elems") &
        result(elements)
      import :: c_int64_t
      integer(c_int64_t), value :: n
      integer(c_int64_t) :: elements
    end function
  end interface

contains
  function vecadd_f32(a, b, c, n, stream) result(status)
    type(c_ptr), value :: a, b, c, stream
    integer(c_int64_t), value :: n
    integer(c_int32_t) :: status
    status = c_vecadd_f32(a, b, c, n, stream)
  end function

  function reduce_f32(x, output, scratch, n, scratch_elements, stream) result(status)
    type(c_ptr), value :: x, output, scratch, stream
    integer(c_int64_t), value :: n, scratch_elements
    integer(c_int32_t) :: status
    status = c_reduce_f32(x, output, scratch, n, scratch_elements, stream)
  end function

  function reduce_f64(x, output, scratch, n, scratch_elements, stream) result(status)
    type(c_ptr), value :: x, output, scratch, stream
    integer(c_int64_t), value :: n, scratch_elements
    integer(c_int32_t) :: status
    status = c_reduce_f64(x, output, scratch, n, scratch_elements, stream)
  end function

  function reduce_scratch_elems(n) result(elements)
    integer(c_int64_t), value :: n
    integer(c_int64_t) :: elements
    elements = c_reduce_scratch_elems(n)
  end function
end module cuda_kernels_c_api
