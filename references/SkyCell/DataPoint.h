#pragma once
#include <ostream>
#include <algorithm>
#include <initializer_list>
#include <iterator>
#include <cstdint>

#ifdef SKYCELL_NATIVE
using Coordinate = short;
#else
using Coordinate = double;
#endif

class DataPoint
{
public:
	int x;
	int y;

	DataPoint(int x, int y);

	friend std::ostream& operator<<(std::ostream& os, const DataPoint& p)
	{
		return os << "<" << p.x << "," << p.y << ">";
	}
};

template <int D>
class DataPointD
{
public:
	Coordinate indices[D]{};
	unsigned char leaf[D]{};
	std::uint32_t id = 0;
	DataPointD() = default;

	Coordinate& operator[](int i) { return indices[i]; }
	Coordinate operator[](int i) const { return indices[i]; }

	DataPointD(std::initializer_list<short> il);

	friend std::ostream& operator<<(std::ostream& os, const DataPointD& p)
	{
		os << "<";
		for (auto& index : p.indices)
		{
			os << index << ",";
		}
		os << ">";
		return os;
	}
};

template <int D>
DataPointD<D>::DataPointD(std::initializer_list<short> il)
{
	std::copy(il.begin(), il.end(), std::begin(indices));
}

using DataPoint3 = DataPointD<3>;

using DataPoint2 = DataPointD<2>;
