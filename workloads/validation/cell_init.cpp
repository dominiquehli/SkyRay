#include "Cell.cuh"
int main() {
  Cell<3> cell{0, 0, 0, true};
  return cell.isFilled ? 0 : 1;
}
