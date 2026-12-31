#include "DataSet3.h"
#include "ParallelShrink.cuh"
#include <limits>
#include <tuple>

using namespace std;

DataSet3::DataSet3(int num, int layer, Storage): kDataPointNum(num), data_points(new vector<DataPoint3>()), layer(layer),
                             pt1(new bool[2][2][2]()),
                             pt2(new bool[4][4][4]()),
                             pt3(new bool[8][8][8]()),
                             pt4(new bool[16][16][16]()),
                             pt5(new bool[32][32][32]()),
                             pt6(new bool[64][64][64]()),
                             pt7(new bool[128][128][128]()),
                             pp(new int[128][128][128][2]())
{
	if (layer < 1 || layer > kMaxLayer) throw std::invalid_argument("Layer outside [1,7]");
}

DataSet3::DataSet3(int num, int layer) : DataSet3(num, layer, Storage{}) {
	init_data_points();
	prepare_cells();
}

DataSet3::DataSet3(const std::vector<std::array<float,3>>& rows, int layer)
    : DataSet3(static_cast<int>(rows.size()), layer, Storage{}) {
  prepare_([&](size_t i) { return rows[i].data(); });
}

DataSet3::DataSet3(const float *rows, int size, int layer)
    : DataSet3(size, layer, Storage{}) {
  prepare_([&](size_t i) { return rows + 3 * i; });
}

template<class Row>
void DataSet3::prepare_(Row at) {
#ifndef SKYRAY_TIMING
  auto start = skycell_bench::Clock::now();
#endif
#ifndef SKYCELL_NATIVE
  // Extend the unit domain only on axes whose canonical values require it.
  std::array<float,3> lo{0,0,0}, hi{1,1,1};
  for (int i = 0; i < kDataPointNum; ++i) {
    const auto *row = at(i);
    for (int d = 0; d < 3; ++d) {
      if (!std::isfinite(row[d])) throw std::invalid_argument("Non-finite coordinate");
      lo[d] = std::min(lo[d], row[d]);
      hi[d] = std::max(hi[d], row[d]);
    }
  }
  // Only an axis spanning more than FLT_MAX needs wider differences.
  std::array<float,3> scale;
  for (int d = 0; d < 3; ++d) {
    const double span = double(hi[d]) - lo[d];
    scale[d] = span > std::numeric_limits<float>::max() ? 0.0f : 128.0f / float(span);
  }
#endif
  data_points->reserve(size_t(kDataPointNum));
  for (size_t id = 0; id < size_t(kDataPointNum); ++id) {
    DataPoint3 p;
    p.id = static_cast<std::uint32_t>(id);
    for (int d = 0; d < 3; ++d) {
      const auto v = at(id)[d];
#ifdef SKYCELL_NATIVE
      if (!(v >= 0 && v < kWidth && v == std::trunc(v))) throw std::invalid_argument("Expected original 15-bit integer domain");
      p[d] = static_cast<short>(v);
      p.leaf[d] = p[d] / (kWidth >> kMaxLayer);
#else
      p[d] = v;
      const float position = scale[d] ? (v - lo[d]) * scale[d]
                                      : float(128.0 * (double(v) - lo[d]) / (double(hi[d]) - lo[d]));
      p.leaf[d] = static_cast<unsigned char>(std::min(127, static_cast<int>(position)));
#endif
    }
    data_points->push_back(p);
  }
#ifndef SKYRAY_TIMING
  skycell_bench::stages.time_adapt = skycell_bench::elapsed(start);
  start = skycell_bench::Clock::now();
#endif
  sort_data_points(layer);
  sort_data_points(layer);
#ifndef SKYRAY_TIMING
  skycell_bench::stages.time_sort = skycell_bench::elapsed(start);
  start = skycell_bench::Clock::now();
#endif
  prepare_cells();
#ifndef SKYRAY_TIMING
  skycell_bench::stages.time_grid = skycell_bench::elapsed(start);
#endif

}

void DataSet3::skyline_points(std::vector<DataPointD<3>>& points, std::vector<DataPointD<3>>& result) const
{
	sort(points.begin(), points.end(), [](const DataPoint3& p1, const DataPoint3& p2)-> bool
	{
		return p1[0] + p1[1] + p1[2] < p2[0] + p2[1] + p2[2];
	});

	vector<DataPoint3> skyline;
	for_each(points.begin(), points.end(), [&skyline](DataPoint3& point)-> void
	{
		if (!count_if(skyline.begin(), skyline.end(), [&point](DataPoint3& p_s) -> bool
		{
			return p_s[0] <= point[0] && p_s[1] <= point[1] && p_s[2] <= point[2];
		}))
		{
			skyline.push_back(point);
		}
	});
	result.insert(result.end(), skyline.begin(), skyline.end());
}

std::vector<DataPoint3> DataSet3::skyline_parallel()
{
	vector<DataPoint3> skyline;
	ParallelShrinker ps;
#ifndef SKYRAY_TIMING
	auto started = skycell_bench::Clock::now();
#endif
	auto cells = ps.shrink_parallel3(*this);
#ifndef SKYRAY_TIMING
	skycell_bench::stages.time_shrink = skycell_bench::elapsed(started);
	skycell_bench::stages.candidate_cells = cells.size();
#endif

	refine_cell(cells, skyline, pp);

	return skyline;
}

std::vector<DataPoint3> DataSet3::skyline_serial()
{
	vector<DataPoint3> skyline;


	vector<vector<KeyCell<3>>> kc(8);
	kc[0] = vector<KeyCell<3>>{ {0, 0, 0 } };

	if (layer >= 1)
		shrink_candidates_serial(kc[0], kc[1], 2, pt1);
	if (layer >= 2)
		shrink_candidates_serial(kc[1], kc[2], 4, pt2);
	if (layer >= 3)
		shrink_candidates_serial(kc[2], kc[3], 8, pt3);
	if (layer >= 4)
		shrink_candidates_serial(kc[3], kc[4], 16, pt4);
	if (layer >= 5)
		shrink_candidates_serial(kc[4], kc[5], 32, pt5);
	if (layer >= 6)
		shrink_candidates_serial(kc[5], kc[6], 64, pt6);
	if (layer >= 7)
		shrink_candidates_serial(kc[6], kc[7], 128, pt7);

	refine(kc[layer], skyline, pp);

	return skyline;
}

void DataSet3::init_data_points()
{
	data_points->reserve(kDataPointNum);
	std::generate_n(back_inserter(*data_points), kDataPointNum, []()-> DataPoint3
	{
		short i1 = (static_cast<short>(rand()) % kWidth);
		short i2 = (static_cast<short>(rand()) % kWidth);
		short i3 = (static_cast<short>(rand()) % kWidth);
		return DataPoint3{i1, i2, i3};
	});
	data_points->emplace_back(DataPoint3{0, 0, 32767});
	data_points->emplace_back(DataPoint3{0, 32767, 0});
	data_points->emplace_back(DataPoint3{32767, 0, 0});

	for (size_t i = 0; i < data_points->size(); ++i) {
		auto &p = (*data_points)[i];
		p.id = i;
		for (int d = 0; d < 3; ++d) p.leaf[d] = static_cast<unsigned char>(p[d] / (kWidth >> kMaxLayer));
	}
	sort_data_points(layer);

	fill_n(pt1[0][0], 1 << 3, 0);
	fill_n(pt2[0][0], 1 << 6, 0);
	fill_n(pt3[0][0], 1 << 9, 0);
	fill_n(pt4[0][0], 1 << 12, 0);
	fill_n(pt5[0][0], 1 << 15, 0);
	fill_n(pt6[0][0], 1 << 18, 0);
	fill_n(pt7[0][0], 1 << 21, 0);

	fill_n(pp[0][0][0], 1 << 22, 0);
	sort_data_points(layer);
}

void DataSet3::prepare_cells()
{
	// Keep the grid address separate from the float used for refinement.

	// layer 6 and points 6
	int i = 0;
	for (auto& p : *data_points)
	{
		int x = p.leaf[0];
		int y = p.leaf[1];
		int z = p.leaf[2];
		#ifndef SKYRAY_TIMING
		if (!pt7[x][y][z]) ++skycell_bench::stages.occupied;
#endif
		pt7[x][y][z] = true;
		if (pp[x][y][z][0] == 0)
		{
			pp[x][y][z][0] = i;
		}
		pp[x][y][z][1] = i + 1;

		i++;
	}

	fill_empty_cells(pt7, pt6, 128);
	fill_empty_cells(pt6, pt5, 64);
	fill_empty_cells(pt5, pt4, 32);
	fill_empty_cells(pt4, pt3, 16);
	fill_empty_cells(pt3, pt2, 8);
	fill_empty_cells(pt2, pt1, 4);
}

void DataSet3::sort_data_points(const int layer)
{
	const int shift = kMaxLayer - layer;

	sort(data_points->begin(), data_points->end(), [=](const DataPoint3& p1, const DataPoint3& p2)-> bool
	{
		const auto p1_0 = p1.leaf[0] >> shift;
		const auto p1_1 = p1.leaf[1] >> shift;
		const auto p1_2 = p1.leaf[2] >> shift;

		const auto p2_0 = p2.leaf[0] >> shift;
		const auto p2_1 = p2.leaf[1] >> shift;
		const auto p2_2 = p2.leaf[2] >> shift;

		// return p1_0 < p2_0 ||
		// 	(p1_0 == p2_0 && p1_1 < p2_1) ||
		// 	(p1_0 == p2_0 && p1_1 == p2_1 && p1_2 < p2_2) ||
		// 	(p1_0 == p2_0 && p1_1 == p2_1 && p1_2 == p2_2 && p1[0] < p2[0]) ||
		// 	(p1_0 == p2_0 && p1_1 == p2_1 && p1_2 == p2_2 && p1[0] == p2[0] && p1[1] < p2[1]) ||
		// 	(p1_0 == p2_0 && p1_1 == p2_1 && p1_2 == p2_2 && p1[0] == p2[0] && p1[1] == p2[1] && p1[2] < p2[2]);

		if (p1_0 < p2_0) return true;
		if (p1_0 > p2_0) return false;
		if (p1_1 < p2_1) return true;
		if (p1_1 > p2_1) return false;
		if (p1_2 < p2_2) return true;
		if (p1_2 > p2_2) return false;
		if (p1[0] < p2[0]) return true;
		if (p1[0] > p2[0]) return false;
		if (p1[1] < p2[1]) return true;
		if (p1[1] > p2[1]) return false;
		if (p1[2] < p2[2]) return true;
		if (p1[2] > p2[2]) return false;
		return true;
	});
}

std::size_t skycell_bench::profile_cells(DataSet3 &index) {
  ParallelShrinker shrinker;
  return shrinker.shrink_parallel3(index).size();
}
